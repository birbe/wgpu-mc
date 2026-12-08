use crate::rp;
use crate::{BLITTER, CLEAR_COLOR_PIPELINE, CLEAR_REGION_PIPELINE, MinecraftResourceManagerAdapter, RENDERER};
use futures::executor::block_on;
use jni::JNIEnv;
use jni::objects::JClass;
use jni::sys::jlong;
use jni_fn::jni_fn;
use parking_lot::Mutex;
#[allow(unused_imports)]
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle,
};
use std::borrow::Cow;
use std::ffi::{CStr, c_char};
use std::iter;
use std::num::NonZero;
#[allow(unused_imports)]
use std::num::NonZeroIsize;
use std::sync::Arc;
use wgpu_mc::wgpu::util::{BufferInitDescriptor, DeviceExt, StagingBelt};
use wgpu_mc::wgpu::{
    self, Extent3d, Limits, Operations, Origin3d, SurfaceCapabilities, SurfaceTexture,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo,
};
use wgpu_mc::{Gpu, WmRenderer};

type BeltAllocation = (wgpu::Buffer, u64, u64);

/// The blit pipeline is built for `Bgra8Unorm`, so prefer it but never assume the
/// platform actually offers it (Metal, Vulkan and GL differ on sRGB variants).
fn preferred_surface_format(caps: &SurfaceCapabilities) -> wgpu::TextureFormat {
    if caps.formats.contains(&wgpu::TextureFormat::Bgra8Unorm) {
        return wgpu::TextureFormat::Bgra8Unorm;
    }
    if caps.formats.contains(&wgpu::TextureFormat::Bgra8UnormSrgb) {
        return wgpu::TextureFormat::Bgra8UnormSrgb;
    }
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|format| {
            !matches!(
                format,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        })
        .unwrap_or(caps.formats[0]);
    log::warn!("surface does not offer Bgra8Unorm; blitting into {format:?} instead");
    format
}

fn preferred_present_mode(
    caps: &SurfaceCapabilities,
    requested: wgpu::PresentMode,
) -> wgpu::PresentMode {
    if caps.present_modes.contains(&requested) {
        requested
    } else {
        wgpu::PresentMode::Fifo
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn configure_surface(
    wm: &WmRenderer,
    width: u32,
    height: u32,
    present_mode: u32,
) {
    let lock = wm.gpu.surface.lock();
    let surface = lock.as_ref().unwrap();

    let caps = surface.get_capabilities(&wm.gpu.adapter);

    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
    // Always allow frame dumps (F8, the capture sequence, or debugging); the
    // surface is only a handful of MB and COPY_SRC has no runtime cost.
    if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }

    let requested_present_mode = match present_mode {
        0 => wgpu::PresentMode::Immediate,
        1 => wgpu::PresentMode::Mailbox,
        2 => wgpu::PresentMode::Fifo,
        3 => wgpu::PresentMode::FifoRelaxed,
        _ => wgpu::PresentMode::Fifo,
    };

    let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        caps.alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto)
    };

    let format = preferred_surface_format(&caps);
    let chosen_present_mode = preferred_present_mode(&caps, requested_present_mode);
    if std::env::var_os("WGPU_MC_PROFILE").is_some() {
        eprintln!(
            "[wgpu-mc] surface format={format:?} present_modes={:?} requested={requested_present_mode:?} using={chosen_present_mode:?}",
            caps.present_modes
        );
    }

    surface.configure(
        &wm.gpu.device,
        &wgpu::SurfaceConfiguration {
            usage,
            format,
            width,
            height,
            present_mode: chosen_present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
            color_space: Default::default(),
        },
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_surface(wm: &WmRenderer) {
    wm.gpu.surface.lock().take();
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn create_device(mut env: JNIEnv, wgpu_native_class: JClass) -> jlong {
    let _ = env_logger::builder().parse_default_env().try_init();
    {
        static CREATES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = CREATES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        log::warn!("create_device call #{count}");
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
        // flags: Default::default()
    });

    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: Default::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .unwrap();

    // Read-write storage textures (used by the Hi-Z mip chain) are a native
    // wgpu extension; enable it when the adapter supports it.
    let adapter_features = adapter.features();
    let mut features = wgpu::Features::DEPTH_CLIP_CONTROL
        | wgpu::Features::IMMEDIATES
        | wgpu::Features::CLEAR_TEXTURE
        // Read-write storage access on R32Float (the Hi-Z chain).
        | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        // Task/mesh shader pipelines (depth prepass + occlusion culling).
        | wgpu::Features::EXPERIMENTAL_MESH_SHADER
        // Raw slang-generated MSL is fed straight to the Metal backend.
        | wgpu::Features::PASSTHROUGH_SHADERS;
    if adapter_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
        features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    } else {
        log::warn!("adapter does not support TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES; Hi-Z occlusion disabled");
    }

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: features,
        required_limits: Limits {
            max_bind_groups: adapter.limits().max_bind_groups,
            ..adapter.limits()
        },
        // Required for any Features::EXPERIMENTAL_* bit to be usable.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        default_queue: wgpu::QueueDescriptor { label: None },
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .unwrap();

    // A validation error in one optional host pipeline must not abort the whole
    // process (panics in FFI land are fatal). Log it and let the frame continue.
    device.on_uncaptured_error(std::sync::Arc::new(|error| {
        log::error!("wgpu uncaptured error: {error}");
    }));

    let gpu = Gpu {
        instance,
        adapter,
        surface: Mutex::new(None),
        device,
        queue,
    };

    // Use the JClass this static native method was invoked on. Calling
    // FindClass here can resolve a copy of WgpuNative from the application
    // classpath (NeoForge puts the mod folder there), which yields the parent
    // classloader and later causes a duplicate class definition when the
    // transformer layer loads WgpuResourceProvider.
    let class_loader = env
        .call_static_method(
            wgpu_native_class,
            "getClassLoader",
            "()Ljava/lang/ClassLoader;",
            &[],
        )
        .unwrap()
        .l()
        .unwrap();
    let class_loader = env.new_weak_ref(&class_loader).unwrap().unwrap();
    let _ = crate::CLASSLOADER.set(class_loader);

    let resource_provider = Arc::new(MinecraftResourceManagerAdapter {
        jvm: env.get_java_vm().unwrap(),
    });

    let wm = WmRenderer::new(Arc::new(gpu), resource_provider);

    let blit_shader = wm
        .gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../res/blit.wgsl"))),
        });

    let blit_layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(wm.bind_group_layouts.get("texture_sampler").unwrap())],
            immediate_size: 0,
        });

    let clear_layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            immediate_size: 4,
        });

    let blitter = wm
        .gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    blend: None,
                    write_mask: Default::default(),
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

    let clear_shader = wm
        .gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("../res/clear.wgsl"))),
        });

    let clear_color_pipeline =
        wm.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&clear_layout),
                vertex: wgpu::VertexState {
                    module: &clear_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &clear_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: Default::default(),
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

    let clear_region_shader = wm
        .gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgpu-mc clear region shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                "../res/clear_region.wgsl"
            ))),
        });
    let clear_region_layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wgpu-mc clear region layout"),
            bind_group_layouts: &[],
            // { u32 color, f32 depth }
            immediate_size: 8,
        });
    let clear_region_pipeline =
        wm.gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wgpu-mc clear region pipeline"),
                layout: Some(&clear_region_layout),
                vertex: wgpu::VertexState {
                    module: &clear_region_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &clear_region_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: Default::default(),
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

    let sampler = wm.gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("wgpu-mc blitter"),
        address_mode_u: Default::default(),
        address_mode_v: Default::default(),
        address_mode_w: Default::default(),
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: Default::default(),
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    });

    drop(CLEAR_COLOR_PIPELINE.set(clear_color_pipeline));
    drop(CLEAR_REGION_PIPELINE.set(clear_region_pipeline));
    drop(BLITTER.set((blitter, sampler)));

    wm.init();
    let _ = RENDERER.set(wm);
    let wm = RENDERER.get().unwrap();
    // Minecraft's main pass is reversed-Z: depth is cleared to 0 and the test
    // is GREATER_EQUAL. The engine graph must match the pass it records into.
    crate::application::load_shaders(
        wm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
        wgpu::CompareFunction::GreaterEqual,
        // The engine applies the same OpenGL->WGPU clip-space Y flip as the
        // GLSL preprocessing, which reverses triangle winding.
        wgpu::FrontFace::Cw,
    );

    wm as *const WmRenderer as usize as jlong
}

#[unsafe(no_mangle)]
pub extern "C" fn create_scene(wm: &WmRenderer, width: u32, height: u32) -> *mut std::ffi::c_void {
    let scene = Box::into_raw(Box::new(wgpu_mc::mc::Scene::new(
        wm,
        Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
    ))) as *mut std::ffi::c_void;
    SCENE_PTR.store(
        scene as *mut wgpu_mc::mc::Scene,
        std::sync::atomic::Ordering::Release,
    );
    scene
}

/// The single scene owned by the host. Meshing is pumped from `present_surface`
/// so chunks are captured and meshed even while Minecraft's own terrain path is
/// active; otherwise switching to the engine would only show chunks compiled
/// after the switch.
static SCENE_PTR: std::sync::atomic::AtomicPtr<wgpu_mc::mc::Scene> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

fn pump_mesher(wm: &WmRenderer) {
    let scene = SCENE_PTR.load(std::sync::atomic::Ordering::Acquire);
    if scene.is_null() {
        return;
    }
    // Safety: the host keeps the scene alive for the lifetime of the renderer.
    let scene = unsafe { &mut *scene };
    wm.mesher.submit_chunk_updates(wm, scene);
    wm.prepare_translucent(scene);
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_scene(scene: *mut std::ffi::c_void) {
    if !scene.is_null() {
        SCENE_PTR
            .compare_exchange(
                scene as *mut wgpu_mc::mc::Scene,
                std::ptr::null_mut(),
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .ok();
        drop(unsafe { Box::from_raw(scene as *mut wgpu_mc::mc::Scene) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn create_surface(wm: &WmRenderer, display: u64, window: u64) {
    #[cfg(windows)]
    let surface = {
        use winapi::shared::windef::HWND;
        use winapi::um::winuser::{GWLP_HINSTANCE, GetWindowLongPtrW};
        let hwnd: HWND = window as HWND;

        let mut win_handle = Win32WindowHandle::new(NonZeroIsize::new(hwnd as isize).unwrap());
        win_handle.hinstance =
            NonZeroIsize::new(unsafe { GetWindowLongPtrW(hwnd as _, GWLP_HINSTANCE) } as isize);

        let handle = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::Windows(WindowsDisplayHandle::new())),
            raw_window_handle: RawWindowHandle::Win32(win_handle),
        };

        unsafe { wm.gpu.instance.create_surface_unsafe(handle).unwrap() }
    };

    #[cfg(target_os = "macos")]
    let surface = {
        use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle};
        use std::ptr::NonNull;

        // SDL only hands us the NSWindow; Metal surfaces need the content view.
        let _ = display;
        let ns_window = window as *mut objc2::runtime::AnyObject;
        assert!(!ns_window.is_null(), "create_surface: null NSWindow");

        let ns_view: *mut objc2::runtime::AnyObject =
            unsafe { objc2::msg_send![ns_window, contentView] };
        let ns_view = NonNull::new(ns_view as *mut std::ffi::c_void)
            .expect("create_surface: NSWindow has no content view");

        let handle = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::AppKit(AppKitDisplayHandle::new())),
            raw_window_handle: RawWindowHandle::AppKit(AppKitWindowHandle::new(ns_view)),
        };
        unsafe { wm.gpu.instance.create_surface_unsafe(handle).unwrap() }
    };

    #[cfg(all(not(windows), not(target_os = "macos")))]
    let surface = {
        use raw_window_handle::{XlibDisplayHandle, XlibWindowHandle};

        use std::ptr::NonNull;

        let handle = XlibDisplayHandle::new(NonNull::new(display as _), 0);

        let handle = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::Xlib(handle)),
            raw_window_handle: RawWindowHandle::Xlib(XlibWindowHandle::new(window as _)),
        };
        unsafe { wm.gpu.instance.create_surface_unsafe(handle).unwrap() }
    };

    let surface_arc = Arc::new(surface);

    *wm.gpu.surface.lock() = Some(surface_arc.clone());
}

#[unsafe(no_mangle)]
pub extern "C" fn create_command_encoder(wm: &WmRenderer) -> Box<wgpu::CommandEncoder> {
    Box::new(
        wm.gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("<wm/mc command encoder>"),
            }),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn create_texture_view(
    wm: &WmRenderer,
    texture: &wgpu::Texture,
    usage: u32,
    base_mip: u32,
    mips: u32,
    array_count: u32,
) -> Box<wgpu::TextureView> {
    let is_cube = (usage & 16) != 0;

    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: None,
        format: Some(texture.format()),
        dimension: Some(if is_cube {
            wgpu::TextureViewDimension::Cube
        } else {
            wgpu::TextureViewDimension::D2
        }),
        usage: None,
        aspect: Default::default(),
        swizzle: Default::default(),
        base_mip_level: base_mip,
        mip_level_count: Some(mips),
        base_array_layer: 0,
        array_layer_count: if array_count == 0 {
            None
        } else {
            Some(array_count)
        },
    });

    Box::new(texture_view)
}

#[unsafe(no_mangle)]
pub extern "C" fn clear_depth_texture(
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    depth: f32,
) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        log::info!("clear_depth_texture: first clear value = {depth}");
    }
    // `CommandEncoder::clear_texture` always clears to zero; depth usually needs
    // 1.0, so clear through a depth-only render pass with the requested value.
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("wgpu-mc clear depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(depth),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn clear_color_texture(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    col: u32,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: Default::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    let col = col.min(u32::MAX - 1);
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
            log::info!("clear color value: {col:#010x}");
        }
    }
    let col = if std::env::var_os("WGPU_MC_TEST_CLEAR").is_some() {
        0xFFFF00FF // magenta, to prove clears reach the attachment
    } else {
        col
    };

    pass.set_pipeline(CLEAR_COLOR_PIPELINE.get().unwrap());
    pass.set_immediates(0, &col.to_ne_bytes());
    pass.draw(0..3, 0..1);
}

/// Clear a rectangular region of a colour+depth render target without
/// touching the rest of it (used when the GUI item atlas recycles a slot).
///
/// A render pass with `Load` and a scissored fullscreen triangle writes both
/// the clear colour and depth only inside the region.
#[unsafe(no_mangle)]
pub extern "C" fn clear_color_and_depth_region(
    encoder: &mut wgpu::CommandEncoder,
    color_texture: &wgpu::Texture,
    col: u32,
    depth_texture: &wgpu::Texture,
    depth: f32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mip: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("clear region color"),
        format: Some(color_texture.format()),
        dimension: Some(wgpu::TextureViewDimension::D2),
        usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
        aspect: wgpu::TextureAspect::All,
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: None,
        swizzle: Default::default(),
    });
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("clear region depth"),
        format: Some(depth_texture.format()),
        dimension: Some(wgpu::TextureViewDimension::D2),
        usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
        aspect: wgpu::TextureAspect::DepthOnly,
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: None,
        swizzle: Default::default(),
    });

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("wgpu-mc clear region"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    let mut params = [0u8; 8];
    params[0..4].copy_from_slice(&col.min(u32::MAX - 1).to_ne_bytes());
    params[4..8].copy_from_slice(&depth.to_ne_bytes());

    pass.set_pipeline(CLEAR_REGION_PIPELINE.get().unwrap());
    pass.set_scissor_rect(x, y, width, height);
    pass.set_immediates(0, &params);
    pass.draw(0..3, 0..1);
}

#[unsafe(no_mangle)]
pub extern "C" fn create_buffer(
    wm: &WmRenderer,
    label: *const c_char,
    usage: u32,
    size: u64,
) -> Box<wgpu::Buffer> {
    let label = unsafe { CStr::from_ptr(label) };

    let mut wgpu_usage_flags = wgpu::BufferUsages::empty();
    wgpu_usage_flags.set(wgpu::BufferUsages::MAP_READ, usage & 1 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::MAP_WRITE, usage & 2 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::COPY_DST, usage & 8 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::COPY_SRC, usage & 16 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::VERTEX, usage & 32 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::INDEX, usage & 64 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::UNIFORM, usage & 128 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::STORAGE, usage & 256 != 0);

    let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label.to_str().unwrap()),
        size: size as _,
        usage: wgpu_usage_flags,
        mapped_at_creation: false,
    });

    Box::new(buffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn create_staging_belt(wm: &WmRenderer) -> Box<StagingBelt> {
    // One belt per frame/encoder. Chunks are suballocated, so per-write
    // `queue.write_buffer` staging buffers no longer appear in the trace.
    Box::new(StagingBelt::new(wm.gpu.device.clone(), 512 * 1024))
}

/// Upload `data` into `buffer` through the staging belt and record the copy in
/// `encoder`. Falls back to `queue.write_buffer` for unaligned writes or
/// buffers without COPY_DST, preserving the old behavior for those cases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn staging_belt_write_buffer(
    wm: &WmRenderer,
    belt: &mut StagingBelt,
    encoder: &mut wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
    data: *const u8,
) {
    if size == 0 {
        return;
    }
    let src = unsafe { std::slice::from_raw_parts(data, size as usize) };
    let aligned = offset % 4 == 0 && size % 4 == 0;
    if !aligned || !buffer.usage().contains(wgpu::BufferUsages::COPY_DST) {
        wm.gpu.queue.write_buffer(buffer, offset, src);
        return;
    }
    let Some(size) = NonZero::new(size) else {
        return;
    };
    let mut view = belt.write_buffer(encoder, buffer, offset, size);
    view.copy_from_slice(src);
}

/// Upload a texture through the staging belt. Rows are padded to the 256-byte
/// requirement and the copy is recorded in `encoder`; no per-upload staging
/// buffer or command encoder is created.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn staging_belt_write_texture(
    belt: &mut StagingBelt,
    encoder: &mut wgpu::CommandEncoder,
    destination: &wgpu::Texture,
    source: *const u8,
    source_size: u64,
    mip_level: u32,
    depth_or_layer: u32,
    dest_x: u32,
    dest_y: u32,
    width: u32,
    height: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let texel_size = destination.format().block_copy_size(None).unwrap();
    let row_bytes = texel_size * width;
    let padded_row_bytes = row_bytes.next_multiple_of(256);
    let total = padded_row_bytes as u64 * height as u64;
    let Some(size) = NonZero::new(total) else {
        return;
    };
    let slice = belt.allocate(size, NonZero::new(256).unwrap());
    {
        let mut view = slice
            .get_mapped_range_mut()
            .expect("staging belt slice is mapped");
        let src = unsafe { std::slice::from_raw_parts(source, source_size as usize) };
        for row in 0..height as usize {
            let src_start = row * row_bytes as usize;
            let src_end = src_start + row_bytes as usize;
            if src_end > src.len() {
                break;
            }
            let dst_start = row * padded_row_bytes as usize;
            let mut dst = view.slice(dst_start..dst_start + row_bytes as usize);
            dst.copy_from_slice(&src[src_start..src_end]);
        }
    }
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer: slice.buffer(),
            layout: wgpu::TexelCopyBufferLayout {
                offset: slice.offset(),
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(height),
            },
        },
        wgpu::TexelCopyTextureInfo {
            texture: destination,
            mip_level,
            origin: Origin3d {
                x: dest_x,
                y: dest_y,
                z: depth_or_layer,
            },
            aspect: Default::default(),
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// Unmap and recycle the belt chunks, scheduling remapping after `encoder` is
/// submitted. Must be called after all staged writes and before submission.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn staging_belt_finish(belt: &mut StagingBelt, encoder: &wgpu::CommandEncoder) {
    belt.finish_and_recall_on_submit(encoder);
}

/// Submit the upload/copy encoder by itself (before the frame's render passes
/// or prepass), and replace it in place so Java's native pointer stays valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flush_copy_encoder(wm: &WmRenderer, copy: &mut wgpu::CommandEncoder) {
    let copy = std::mem::replace(
        copy,
        wm.gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgpu-mc copy persistent encoder"),
            }),
    );
    wm.gpu.queue.submit([copy.finish()]);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn belt_allocate(
    belt: &mut StagingBelt,
    size: u64,
    alignment: u64,
) -> Box<BeltAllocation> {
    let allocation = belt.allocate(
        NonZero::new(size).unwrap(),
        NonZero::new(alignment).unwrap(),
    );
    Box::new((
        allocation.buffer().clone(),
        allocation.offset(),
        allocation.size(),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn write_to_buffer(
    wm: &WmRenderer,
    buffer: &wgpu::Buffer,
    start: u64,
    length: u64,
    data: *const u8,
) {
    let bytes = std::slice::from_raw_parts(data, length as _);
    if std::env::var_os("WGPU_MC_UNIFORM_LOG").is_some()
        && buffer.usage().contains(wgpu::BufferUsages::UNIFORM)
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 40 {
            let floats: Vec<f32> = bytes
                .chunks_exact(4)
                .take(16)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            log::info!("uniform write size={length} head={floats:?}");
        }
    }
    wm.gpu.queue.write_buffer(buffer, start, bytes);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn flush_encoder(wm: &WmRenderer, encoder: &mut wgpu::CommandEncoder) {
    let encoder = std::mem::replace(
        encoder,
        wm.gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }),
    );

    wm.gpu.queue.submit([encoder.finish()]);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn copy_buffer_to_buffer(
    wm: &WmRenderer,
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    dest: &wgpu::Buffer,
    src_offset: u64,
    dest_offset: u64,
    length: u64,
) {
    encoder.copy_buffer_to_buffer(src, src_offset as _, dest, dest_offset, Some(length as _));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn copy_texture_to_buffer(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    dest: &wgpu::Buffer,
    offset: u64,
    mip: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) {
    let src_info = wgpu::TexelCopyTextureInfo {
        texture: &source,
        mip_level: mip,
        origin: Origin3d { x: x, y: y, z: 0 },
        aspect: wgpu::TextureAspect::All,
    };
    let destination = wgpu::TexelCopyBufferInfo {
        buffer: dest,
        layout: TexelCopyBufferLayout {
            offset,
            bytes_per_row: Some(width * source.format().block_copy_size(None).unwrap()),
            rows_per_image: Some(height),
        },
    };
    let copy_size = Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };

    encoder.copy_texture_to_buffer(src_info, destination, copy_size);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn copy_texture_to_texture(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    destination: &wgpu::Texture,
    mip: u32,
    dest_x: u32,
    dest_y: u32,
    src_x: u32,
    src_y: u32,
    width: u32,
    height: u32,
) {
    let src_info = wgpu::TexelCopyTextureInfo {
        texture: &source,
        mip_level: mip,
        origin: Origin3d {
            x: src_x,
            y: src_y,
            z: 0,
        },
        aspect: wgpu::TextureAspect::All,
    };
    let dest_info = wgpu::TexelCopyTextureInfo {
        texture: &destination,
        mip_level: mip,
        origin: Origin3d {
            x: dest_x,
            y: dest_y,
            z: 0,
        },
        aspect: wgpu::TextureAspect::All,
    };

    let extent = Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    encoder.copy_texture_to_texture(src_info, dest_info, extent);
}

#[unsafe(no_mangle)]
pub extern "C" fn create_sampler(
    wm: &WmRenderer,
    address_mode_u: u32,
    address_mode_v: u32,
    min_filter: u32,
    mag_filter: u32,
    _max_anisotropy: f32,
    _max_lod: f64,
) -> Box<wgpu::Sampler> {
    Box::new(wm.gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: None,
        address_mode_u: if address_mode_u == 0 {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_v: if address_mode_v == 0 {
            wgpu::AddressMode::Repeat
        } else {
            wgpu::AddressMode::ClampToEdge
        },
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: if mag_filter == 0 {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        },
        min_filter: if min_filter == 0 {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        },
        mipmap_filter: Default::default(),
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_sampler(_: Box<wgpu::Sampler>) {}

#[unsafe(no_mangle)]
pub extern "C" fn unmap_buffer(buffer: &wgpu::Buffer) {
    buffer.unmap();
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_buffer_view(_: Box<wgpu::BufferView>) {}

#[unsafe(no_mangle)]
pub extern "C" fn write_buffer_with(
    wm: &WmRenderer,
    buffer: &wgpu::Buffer,
    data: *const u8,
    len: u64,
) {
    let mut view = wm
        .gpu
        .queue
        .write_buffer_with(buffer, 0, NonZero::new(len).unwrap())
        .unwrap();

    view.copy_from_slice(unsafe { std::slice::from_raw_parts(data, len as usize) });
}

#[unsafe(no_mangle)]
pub extern "C" fn allocate_gpu_buffer_mapped(
    wm: &WmRenderer,
    size: u64,
    usages: u64,
) -> Box<wgpu::Buffer> {
    Box::new(wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE,
        mapped_at_creation: true,
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn acquire_next_texture(wm: &WmRenderer) -> *mut SurfaceTexture {
    let lock = wm.gpu.surface.lock();
    let surface = lock.as_ref().unwrap().get_current_texture();

    if let wgpu::CurrentSurfaceTexture::Success(surface_texture) = surface {
        Box::into_raw(Box::new(surface_texture))
    } else {
        0 as _
    }
}

static FRAME_DUMP_REQUEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Destination for the pending frame dump. When set, the next presented frame
/// is written there (instead of the fixed debug path) and no textures are
/// dumped. Used by the automated screenshot sequence.
static FRAME_DUMP_PATH: Mutex<Option<String>> = Mutex::new(None);

/// Minecraft renders its lightmap into this 16x16 texture every frame. The
/// engine terrain shader samples it directly so light colours, sky darkening,
/// ambient light and the brightness option match the vanilla path.
static LIGHTMAP_TEXTURE: Mutex<Option<wgpu::Texture>> = Mutex::new(None);

/// The live Minecraft lightmap, if it has been created yet.
pub fn lightmap_texture() -> Option<wgpu::Texture> {
    LIGHTMAP_TEXTURE.lock().clone()
}

/// Debug hotkey (F7): dump the presented frame and every live texture.
#[unsafe(no_mangle)]
pub extern "C" fn request_frame_dump() {
    FRAME_DUMP_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Dump the next presented frame to `path` as a PPM (no texture dump).
///
/// Called from the Fabric capture sequence so a single run can save the
/// Minecraft-rendered frame and the wgpu-mc-rendered frame for comparison.
/// `path` is a UTF-8 byte buffer passed through Panama.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn request_frame_dump_to(path: *const u8, path_len: usize) {
    if path.is_null() || path_len == 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(path, path_len) };
    let Ok(path) = std::str::from_utf8(bytes) else {
        return;
    };
    if path.is_empty() {
        return;
    }
    *FRAME_DUMP_PATH.lock() = Some(path.to_string());
    FRAME_DUMP_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn present_surface(wm: &WmRenderer, surface_texture: Box<SurfaceTexture>) {
    // Reset the per-frame meshing budget once, before any of the submit calls
    // in this frame (pump_mesher here, prepare_occlusion/render_engine too).
    wm.mesher.begin_frame();
    pump_mesher(wm);
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static PRESENTS: AtomicU32 = AtomicU32::new(0);
        let present = PRESENTS.fetch_add(1, Ordering::Relaxed);
        if std::env::var_os("WGPU_MC_DUMP_TEXES_AT").is_some() && present % 150 == 100 {
            log::info!("dumping all textures at present {present}");
            dump_all_textures(wm, "/tmp/wgpu_mc_tex");
        }
    }
    if FRAME_DUMP_REQUEST.swap(false, std::sync::atomic::Ordering::Relaxed) {
        match FRAME_DUMP_PATH.lock().take() {
            Some(path) => {
                dump_surface_texture_to(wm, &surface_texture, &path);
                log::info!("frame dump written to {path}");
            }
            None => {
                dump_surface_texture_to(wm, &surface_texture, "/tmp/wgpu_mc_surface.ppm");
                dump_all_textures(wm, "/tmp/wgpu_mc_tex");
                log::info!("frame dump written to /tmp/wgpu_mc_surface.ppm and /tmp/wgpu_mc_tex/");
            }
        }
    }
    dump_surface_texture(wm, &surface_texture);
    maybe_log_surface_pixel(wm, &surface_texture);
    wm.gpu.queue.present(*surface_texture);
}

/// Debug helper: dump the presented surface texture (what the window shows).
fn dump_surface_texture(wm: &WmRenderer, surface_texture: &SurfaceTexture) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static FRAME: AtomicU32 = AtomicU32::new(0);

    let Ok(path) = std::env::var("WGPU_MC_DUMP_SURFACE") else {
        if let Ok(every) = std::env::var("WGPU_MC_DUMP_SURFACE_EVERY") {
            let every: u32 = every.parse().unwrap_or(120).max(1);
            let frame = FRAME.fetch_add(1, Ordering::Relaxed);
            if frame % every == 0 {
                let path = format!("/tmp/wgpu_mc_surface_{:05}.ppm", frame / every);
                dump_surface_texture_to(wm, surface_texture, &path);
            }
        }
        return;
    };
    let target: u32 = std::env::var("WGPU_MC_DUMP_SURFACE_FRAME")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(300);
    if FRAME.fetch_add(1, Ordering::Relaxed) != target {
        return;
    }
    dump_surface_texture_to(wm, surface_texture, &path);
}

/// Read one pixel from the presented surface and log it. Used by the automated
/// sky check: sample a point above the horizon, away from the HUD crosshair.
fn maybe_log_surface_pixel(wm: &WmRenderer, surface_texture: &SurfaceTexture) {
    let Ok(target) = std::env::var("WGPU_MC_SKY_PIXEL_FRAME") else {
        return;
    };
    let target: u32 = target.parse().unwrap_or(120);
    static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let frame = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if frame != target {
        return;
    }
    let texture = &surface_texture.texture;
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        log::warn!("sky pixel check skipped: surface has no COPY_SRC");
        return;
    }
    let width = texture.width();
    let height = texture.height();
    let x = width / 2;
    let y = height / 8;
    let bpp = texture.format().block_copy_size(None).unwrap_or(4);
    let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgpu-mc sky pixel readback"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgpu-mc sky pixel"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
        },
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    wm.gpu.queue.submit([encoder.finish()]);
    let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    if receiver.recv().ok().and_then(Result::ok).is_none() {
        return;
    }
    if let Ok(view) = slice.get_mapped_range() {
        let bgra = matches!(
            texture.format(),
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let (r, g, b) = if bgra {
            (view[2], view[1], view[0])
        } else {
            (view[0], view[1], view[2])
        };
        log::info!(
            "sky pixel at frame {frame}: rgb({r}, {g}, {b}) at ({x}, {y}) bpp={bpp}"
        );
    }
}

fn dump_surface_texture_to(wm: &WmRenderer, surface_texture: &SurfaceTexture, path: &str) {
    let texture = &surface_texture.texture;
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        log::warn!("surface texture has no COPY_SRC; cannot dump");
        return;
    }
    let format = texture.format();
    let width = texture.width();
    let height = texture.height();
    let bpp = format.block_copy_size(None).unwrap_or(4);
    let row_bytes = width * bpp;
    let padded_row_bytes = row_bytes.next_multiple_of(256);
    let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgpu-mc surface dump"),
        size: (padded_row_bytes * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgpu-mc surface dump"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    wm.gpu.queue.submit([encoder.finish()]);
    let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());

    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let Ok(view) = slice.get_mapped_range() else {
        return;
    };

    let bgra = matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let mut out = Vec::with_capacity((width * height * 3) as usize + 32);
    out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for y in 0..height {
        let row =
            &view[(y * padded_row_bytes) as usize..(y * padded_row_bytes + row_bytes) as usize];
        for x in 0..width {
            let i = (x * bpp) as usize;
            let (r, g, b) = if bgra {
                (row[i + 2], row[i + 1], row[i])
            } else {
                (row[i], row[i + 1], row[i + 2])
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    match std::fs::write(path, out) {
        Ok(()) => log::info!("wrote surface dump {path} ({format:?} {width}x{height})"),
        Err(error) => log::warn!("failed to write {path}: {error}"),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn copy_buffer_to_texture(
    wm: &WmRenderer,
    encoder: &mut wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    buffer_start: u64,
    _buffer_end: u64,
    source_x: u32,
    source_y: u32,
    source_width: u32,
    source_height: u32,
    destination: &wgpu::Texture,
    destination_x: u32,
    destination_y: u32,
    copy_width: u32,
    copy_height: u32,
    mip_level: u32,
    layer: u32,
) {
    if std::env::var_os("WGPU_MC_TEX_LOG").is_some() && destination.width() >= 256 {
        log::info!(
            "copy_buffer_to_texture {:?} {}x{} src {source_x},{source_y} {source_width}x{source_height} -> {destination_x},{destination_y} {copy_width}x{copy_height} mip={mip_level} layer={layer} buffer_start={buffer_start} buffer_size={}",
            destination.format(),
            destination.width(),
            destination.height(),
            buffer.size()
        );
    }
    let buffer_size = buffer.size();

    let texel_size_direct = destination.format().block_copy_size(None).unwrap() as u64;
    let src_row_bytes_direct = source_width as u64 * texel_size_direct;
    if src_row_bytes_direct % 256 == 0 {
        // The common case: rows are already 256-byte aligned, so upload
        // straight from the source buffer instead of copying row by row.
        let source_offset = buffer_start
            + (source_x as u64 + source_y as u64 * source_width as u64) * texel_size_direct;
        encoder.copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: source_offset,
                    bytes_per_row: Some(src_row_bytes_direct as u32),
                    rows_per_image: Some(copy_height),
                },
            },
            TexelCopyTextureInfo {
                texture: destination,
                mip_level,
                origin: Origin3d {
                    x: destination_x,
                    y: destination_y,
                    z: layer,
                },
                aspect: Default::default(),
            },
            Extent3d {
                width: copy_width,
                height: copy_height,
                depth_or_array_layers: 1,
            },
        );
        return;
    }

    let source_width_u64 = source_width as u64;
    let source_height_u64 = source_height as u64;

    let texel_size = destination.format().block_copy_size(None).unwrap() as u64;

    let offset_texels = source_x as u64 + source_y as u64 * source_width_u64;

    let source_offset = buffer_start + offset_texels * texel_size;

    let src_row_bytes = source_width_u64 * texel_size;

    let aligned_row_bytes = src_row_bytes.next_multiple_of(256);

    let scratch = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: aligned_row_bytes * source_height_u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut valid_rows = 0u32;

    for row in 0..source_height_u64 {
        let src_row_offset = source_offset + row * src_row_bytes;

        let dst_row_offset = row * aligned_row_bytes;

        let src_end = src_row_offset + src_row_bytes;
        if src_row_offset >= buffer_size || src_end > buffer_size {
            continue;
        }

        if src_row_offset % 4 != 0 || src_row_bytes % 4 != 0 {
            continue;
        }

        encoder.copy_buffer_to_buffer(
            buffer,
            src_row_offset,
            &scratch,
            dst_row_offset,
            src_row_bytes,
        );

        valid_rows += 1;
    }

    encoder.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: &scratch,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(aligned_row_bytes as u32),
                rows_per_image: Some(valid_rows),
            },
        },
        TexelCopyTextureInfo {
            texture: destination,
            mip_level,
            origin: Origin3d {
                x: destination_x,
                y: destination_y,
                z: layer,
            },
            aspect: Default::default(),
        },
        Extent3d {
            width: copy_width,
            height: valid_rows.min(copy_height),
            depth_or_array_layers: 1,
        },
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn write_to_texture(
    wm: &WmRenderer,
    destination: &wgpu::Texture,
    source: *const u8,
    source_size: u64,
    mip_level: u32,
    depth_or_array_layers: u32,
    dest_x: u32,
    dest_y: u32,
    width: u32,
    height: u32,
) {
    if std::env::var_os("WGPU_MC_TEX_LOG").is_some() && destination.width() >= 256 {
        log::info!(
            "write_to_texture {:?} {}x{} mip={mip_level} layer={depth_or_array_layers} at {dest_x},{dest_y} {width}x{height} bytes={source_size}",
            destination.format(),
            destination.width(),
            destination.height()
        );
    }
    let texel_size = destination.format().block_copy_size(None).unwrap();
    let row_bytes = texel_size * width;
    let padded_row_bytes = row_bytes.next_multiple_of(256);
    let src = unsafe { std::slice::from_raw_parts(source, source_size as _) };

    if padded_row_bytes == row_bytes {
        wm.gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &destination,
                mip_level,
                origin: Origin3d {
                    x: dest_x,
                    y: dest_y,
                    z: depth_or_array_layers,
                },
                aspect: Default::default(),
            },
            src,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(height),
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        return;
    }

    // `queue.write_texture` requires 256-byte-aligned rows. Small uploads such
    // as the 16x16 lightmap (64-byte rows) would otherwise be rejected, leaving
    // the texture black; stage them through a padded staging buffer instead.
    let mut staged = vec![0u8; (padded_row_bytes * height) as usize];
    for row in 0..height {
        let src_start = (row * row_bytes) as usize;
        let src_end = src_start + row_bytes as usize;
        if src_end > src.len() {
            break;
        }
        let dst_start = (row * padded_row_bytes) as usize;
        staged[dst_start..dst_start + row_bytes as usize].copy_from_slice(&src[src_start..src_end]);
    }
    let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgpu-mc texture staging"),
        size: staged.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    wm.gpu.queue.write_buffer(&buffer, 0, &staged);
    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wgpu-mc texture staging copy"),
        });
    encoder.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(height),
            },
        },
        TexelCopyTextureInfo {
            texture: &destination,
            mip_level,
            origin: Origin3d {
                x: dest_x,
                y: dest_y,
                z: depth_or_array_layers,
            },
            aspect: Default::default(),
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    wm.gpu.queue.submit([encoder.finish()]);
}

#[unsafe(no_mangle)]
pub extern "C" fn submit_command_encoder(wm: &WmRenderer, encoder: Box<wgpu::CommandEncoder>) {
    wm.gpu.queue.submit([encoder.finish()]);
}

static GPU_CAPTURE_REQUEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Start a Metal GPU trace on the next presented frame (if `WGPU_MC_CAPTURE` is
/// set). Used by the capture sequence so the trace contains the engine frame.
#[unsafe(no_mangle)]
pub extern "C" fn request_gpu_capture() {
    GPU_CAPTURE_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Debug helper: capture a Metal GPU trace with Xcode's capture manager.
///
/// Set `WGPU_MC_CAPTURE=/path/frame.gputrace` (and optionally
/// `WGPU_MC_CAPTURE_FRAMES=N`, default 3). The trace can be opened in Xcode's
/// Metal debugger to inspect every draw call and attachment.
#[cfg(target_os = "macos")]
fn capture_step(device: &wgpu::Device, frame: u32) {
    use objc2_foundation::{NSString, NSURL};
    use objc2_metal::{
        MTLCaptureDescriptor, MTLCaptureDestination, MTLCaptureManager,
        MTLCreateSystemDefaultDevice,
    };
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI32, Ordering};

    static STATE: AtomicI32 = AtomicI32::new(-2);

    if std::env::var_os("WGPU_MC_CAPTURE").is_none() {
        return;
    }
    let delay: u32 = std::env::var("WGPU_MC_CAPTURE_DELAY")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let requested = GPU_CAPTURE_REQUEST.swap(false, std::sync::atomic::Ordering::Relaxed);
    if !requested && frame < delay {
        return;
    }
    let frames: i32 = std::env::var("WGPU_MC_CAPTURE_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3);
    let path: &'static str = {
        static PATH: OnceLock<String> = OnceLock::new();
        PATH.get_or_init(|| std::env::var("WGPU_MC_CAPTURE").unwrap())
    };

    let state = STATE.load(Ordering::Relaxed);
    if state == -2 {
        // First blit: start capturing.
        let started = unsafe {
            let Some(mtl_device) = MTLCreateSystemDefaultDevice() else {
                log::error!("Metal capture: no system default device");
                return;
            };
            let manager = MTLCaptureManager::sharedCaptureManager();
            if manager.isCapturing() {
                false
            } else {
                let descriptor = MTLCaptureDescriptor::new();
                let capture_object: &objc2::runtime::AnyObject = mtl_device.as_ref();
                descriptor.setCaptureObject(Some(capture_object));
                descriptor.setDestination(MTLCaptureDestination::GPUTraceDocument);
                let url = NSURL::fileURLWithPath(&NSString::from_str(path));
                descriptor.setOutputURL(Some(&url));
                match manager.startCaptureWithDescriptor_error(&descriptor) {
                    Ok(()) => {
                        log::info!("Metal capture started -> {path} ({frames} frames)");
                        true
                    }
                    Err(error) => {
                        log::error!("Metal capture failed to start: {error:?}");
                        false
                    }
                }
            }
        };
        STATE.store(if started { frames } else { -1 }, Ordering::Relaxed);
        return;
    }

    if state > 0 {
        let remaining = state - 1;
        STATE.store(remaining, Ordering::Relaxed);
        if remaining == 0 {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            unsafe {
                let manager = MTLCaptureManager::sharedCaptureManager();
                if manager.isCapturing() {
                    manager.stopCapture();
                    log::info!("Metal capture written to {path}");
                }
            }
        }
    }
    let _ = frame;
}

#[cfg(not(target_os = "macos"))]
fn capture_step(_device: &wgpu::Device, _frame: u32) {}

/// Debug helper: log cumulative render-pass/draw counters every 120 frames.
fn log_render_counters() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static FRAMES: AtomicU32 = AtomicU32::new(0);

    let frame = FRAMES.fetch_add(1, Ordering::Relaxed);
    if frame % 120 == 0 {
        log::info!(
            "frame {frame}: render_passes={} draw_calls={} vertices={}",
            rp::RENDER_PASSES.load(Ordering::Relaxed),
            rp::DRAW_CALLS.load(Ordering::Relaxed),
            rp::DRAWN_VERTICES.load(Ordering::Relaxed),
        );
    }
    frame
}

/// Registry of created textures, used by `WGPU_MC_DUMP_TEXES`.
type TextureRegistry =
    parking_lot::Mutex<Vec<(String, u32, wgpu::TextureFormat, Option<wgpu::Texture>)>>;

static TEXTURE_REGISTRY: std::sync::OnceLock<TextureRegistry> = std::sync::OnceLock::new();

fn texture_registry() -> &'static TextureRegistry {
    TEXTURE_REGISTRY.get_or_init(|| parking_lot::Mutex::new(Vec::new()))
}

fn dump_all_textures(wm: &WmRenderer, dir: &str) {
    let entries: Vec<(String, u32, wgpu::TextureFormat, wgpu::Texture)> = texture_registry()
        .lock()
        .iter()
        .filter_map(|(label, mips, format, texture)| {
            texture
                .as_ref()
                .map(|texture| (label.clone(), *mips, *format, texture.clone()))
        })
        .collect();
    let _ = std::fs::create_dir_all(dir);

    for (index, (label, _mips, format, texture)) in entries.iter().enumerate() {
        let width = texture.width();
        let height = texture.height();
        if width == 0
            || height == 0
            || width > 4096
            || height > 4096
            || format.is_depth_stencil_format()
            || (width > 32 && width < 512)
        {
            continue;
        }
        if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            continue;
        }
        let bpp = format.block_copy_size(None).unwrap_or(4);
        let row_bytes = width * bpp;
        let padded_row_bytes = row_bytes.next_multiple_of(256);
        let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wgpu-mc texture dump"),
            size: (padded_row_bytes * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = wm
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        wm.gpu.queue.submit([encoder.finish()]);
        let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(view) = slice.get_mapped_range() else {
            continue;
        };
        let bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut out = Vec::with_capacity((width * height * 3) as usize + 32);
        out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
        for y in 0..height {
            let row =
                &view[(y * padded_row_bytes) as usize..(y * padded_row_bytes + row_bytes) as usize];
            for x in 0..width {
                let i = (x * bpp) as usize;
                let (r, g, b) = if bgra {
                    (row[i + 2], row[i + 1], row[i])
                } else {
                    (row[i], row[i + 1], row[i + 2])
                };
                out.extend_from_slice(&[r, g, b]);
            }
        }
        let safe: String = label
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = format!("{dir}/tex-{index:03}-{safe}-{width}x{height}.ppm");
        if std::fs::write(&path, out).is_ok() {
            log::info!("dumped {path}");
        }
    }
}

/// Debug helper: dump the blit source texture to a PPM at `WGPU_MC_DUMP_FRAME`.
///
/// The copy is recorded into the frame's own encoder so it runs after that
/// frame's draws; the buffer is read back on a later frame.
fn maybe_dump_texture(
    wm: &WmRenderer,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    frame: u32,
) {
    use std::sync::Mutex;

    struct Pending {
        buffer: wgpu::Buffer,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    }

    static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

    let Ok(path) = std::env::var("WGPU_MC_DUMP") else {
        return;
    };
    let target: u32 = std::env::var("WGPU_MC_DUMP_FRAME")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(180);

    // Read back the previous frame's copy.
    if frame > target {
        let pending = PENDING.lock().unwrap().take();
        if let Some(Pending {
            buffer,
            width,
            height,
            format,
        }) = pending
        {
            let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let slice = buffer.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            if let Ok(view) = slice.get_mapped_range() {
                let bpp = format.block_copy_size(None).unwrap_or(4);
                let row_bytes = width * bpp;
                let padded_row_bytes = row_bytes.next_multiple_of(256);
                let mut out = Vec::with_capacity((width * height * 3) as usize + 32);
                out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
                let bgra = matches!(
                    format,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
                );
                for y in 0..height {
                    let row = &view[(y * padded_row_bytes) as usize
                        ..(y * padded_row_bytes + row_bytes) as usize];
                    for x in 0..width {
                        let i = (x * bpp) as usize;
                        let (r, g, b) = if bgra {
                            (row[i + 2], row[i + 1], row[i])
                        } else {
                            (row[i], row[i + 1], row[i + 2])
                        };
                        out.extend_from_slice(&[r, g, b]);
                    }
                }
                match std::fs::write(&path, out) {
                    Ok(()) => log::info!("wrote {path}"),
                    Err(error) => log::warn!("failed to write {path}: {error}"),
                }
            }
        }
        return;
    }

    if frame != target {
        return;
    }

    if let Ok(dir) = std::env::var("WGPU_MC_DUMP_TEXES") {
        dump_all_textures(wm, &dir);
    }

    let format = texture.format();
    let width = texture.width();
    let height = texture.height();
    log::info!(
        "recording frame dump {format:?} {width}x{height} usage {:?} to {path}",
        texture.usage()
    );
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        log::warn!("frame texture has no COPY_SRC usage; cannot dump");
        return;
    }

    let bpp = format.block_copy_size(None).unwrap_or(4);
    let padded_row_bytes = (width * bpp).next_multiple_of(256);
    let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wgpu-mc frame dump"),
        size: (padded_row_bytes * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    *PENDING.lock().unwrap() = Some(Pending {
        buffer,
        width,
        height,
        format,
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn blit_from_texture(
    wm: &WmRenderer,
    encoder: &mut wgpu::CommandEncoder,
    texture_view: &wgpu::TextureView,
    texture: &wgpu::Texture,
    surface_texture: &SurfaceTexture,
) {
    let (blitter, sampler) = BLITTER.get().unwrap();

    let frame = log_render_counters();
    capture_step(&wm.gpu.device, frame);

    maybe_dump_texture(wm, encoder, texture, frame);

    let surface_view = surface_texture
        .texture
        .create_view(&wgpu::TextureViewDescriptor {
            label: None,
            format: Some(surface_texture.texture.format()),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
            aspect: Default::default(),
            swizzle: Default::default(),
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        });

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("wgpu-mc blit pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &surface_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    let bg = wm.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &wm.bind_group_layouts.get("texture_sampler").unwrap(),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    pass.set_pipeline(blitter);
    pass.set_bind_group(0, &bg, &[]);
    pass.draw(0..3, 0..1);

    // The caller owns this encoder and submits it once the whole frame is
    // recorded; submitting here would blit before the frame's draws run.
    drop(pass);
}

#[unsafe(no_mangle)]
pub extern "C" fn create_buffer_init(
    wm: &WmRenderer,
    label: *const c_char,
    usage: u32,
    data: *mut u8,
    size: u64,
) -> Box<wgpu::Buffer> {
    let label = unsafe { CStr::from_ptr(label) };
    let data = unsafe { std::slice::from_raw_parts(data, size as _) };

    if std::env::var_os("WGPU_MC_VERTEX_LOG").is_some() && usage & 32 != 0 {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 24 {
            let floats: Vec<f32> = data
                .chunks_exact(4)
                .take(16)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            log::info!(
                "vertex buffer init label={:?} size={size} head={floats:?}",
                label.to_str()
            );
        }
    }

    let diff = data.len().next_multiple_of(16) - data.len();

    let padded_data: Vec<u8> = data
        .iter()
        .copied()
        .chain(iter::repeat(0).take(diff))
        .collect();

    let mut wgpu_usage_flags = wgpu::BufferUsages::empty();
    wgpu_usage_flags.set(wgpu::BufferUsages::MAP_READ, usage & 1 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::MAP_WRITE, usage & 2 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::COPY_DST, usage & 8 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::COPY_SRC, usage & 16 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::VERTEX, usage & 32 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::INDEX, usage & 64 != 0);
    wgpu_usage_flags.set(wgpu::BufferUsages::UNIFORM, usage & 128 != 0);

    let buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label.to_str().unwrap()),
        usage: wgpu_usage_flags,
        contents: &padded_data,
    });

    Box::new(buffer)
}

#[unsafe(no_mangle)]
pub extern "C" fn create_texture(
    wm: &WmRenderer,
    format_id: u32,
    width: u32,
    height: u32,
    depth_or_layers: u32,
    usage: u32,
    name: *const c_char,
    mips: u32,
) -> Box<wgpu::Texture> {
    let mut wgpu_usage_flags = wgpu::TextureUsages::empty();

    wgpu_usage_flags.set(wgpu::TextureUsages::COPY_DST, usage & 1 != 0);
    wgpu_usage_flags.set(wgpu::TextureUsages::COPY_SRC, usage & 2 != 0);
    wgpu_usage_flags.set(wgpu::TextureUsages::TEXTURE_BINDING, usage & 4 != 0);
    wgpu_usage_flags.set(wgpu::TextureUsages::RENDER_ATTACHMENT, usage & 8 != 0);

    let format = rp::texture_format(format_id);

    let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap();
    {
        let mut registry = texture_registry().lock();
        if registry.len() < 4096 {
            registry.push((name.to_string(), mips, format, None));
        }
    }
    if std::env::var_os("WGPU_MC_TEX_LOG").is_some() {
        log::info!(
            "create_texture {name} {format:?} {width}x{height} layers={depth_or_layers} mips={mips} usage={usage}"
        );
    }
    let texture = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(name),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth_or_layers,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu_usage_flags,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    if let Some(entry) = texture_registry().lock().last_mut() {
        if entry.3.is_none() {
            entry.3 = Some(texture.clone());
        }
    }

    if name == "Lightmap" {
        *LIGHTMAP_TEXTURE.lock() = Some(texture.clone());
        log::info!("captured Minecraft lightmap texture ({format:?} {width}x{height})");
        // The graph is usually built during the startup resource reload, before
        // the world (and thus the lightmap) exists. Rebuild it now so the
        // terrain shader binds the real lightmap instead of the white fallback.
        if crate::RENDER_GRAPH.get().is_some() {
            crate::application::load_shaders(
                wm,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureFormat::Depth32Float,
                wgpu::CompareFunction::GreaterEqual,
                wgpu::FrontFace::Cw,
            );
            log::info!("engine graph rebuilt with the Minecraft lightmap");
        }
    }

    Box::new(texture)
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_texture(_: Box<wgpu::Texture>) {}

#[unsafe(no_mangle)]
pub extern "C" fn drop_texture_view(_: Box<wgpu::TextureView>) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_buffer(_: Box<wgpu::Buffer>) {}

#[unsafe(no_mangle)]
pub extern "C" fn max_texture_size(wm: &WmRenderer) -> u32 {
    wm.gpu.device.limits().max_texture_dimension_2d
}

#[unsafe(no_mangle)]
pub extern "C" fn min_uniform_offset_alignment(wm: &WmRenderer) -> u32 {
    wm.gpu.device.limits().min_uniform_buffer_offset_alignment
}

/// Whether the engine terrain pipeline compiled (used to guard the F6 toggle).
#[unsafe(no_mangle)]
pub extern "C" fn engine_terrain_available() -> bool {
    crate::RENDER_GRAPH
        .get()
        .map(|graph| graph.lock().has_pipeline("occlusion"))
        .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn render_engine_into_pass(
    wm: &WmRenderer,
    scene: *mut std::ffi::c_void,
    pass: &mut wgpu::RenderPass,
) {
    let _ = wm;
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    wm.mesher.submit_chunk_updates(wm, scene);
    // Geometry may have been installed after the prepass; keep the section
    // table (and its task-shader bind group) in step with the buffer.
    scene.sync_mesh_shader(wm);
    wm.prepare_translucent(scene);
    if let Some(graph) = crate::RENDER_GRAPH.get() {
        graph.lock().render_terrain_into_pass(wm, pass, scene);
    }
}

/// Build the Hi-Z chain from the depth prepass for the frame that is about to
/// be recorded. Called before Minecraft opens its main render pass.
#[unsafe(no_mangle)]
pub extern "C" fn prepare_occlusion(wm: &WmRenderer, scene: *mut std::ffi::c_void) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    wm.mesher.submit_chunk_updates(wm, scene);
    // New sections must be in the section table before the prepass draws it;
    // the occlusion pass that follows re-syncs after any late updates.
    scene.sync_mesh_shader(wm);
    if let Some(graph) = crate::RENDER_GRAPH.get() {
        // Depth prepass (last frame's visible sections) + Hi-Z build. Runs in
        // its own command buffer, before Minecraft opens the main pass that
        // the occlusion pipeline draws into.
        graph.lock().prepare_occlusion_frame(wm, scene);
    }
}

/// Read back the installed section meshes and log each one's world-space
/// bounding box. This checks the GPU mesher, the batch copy and the scene
/// allocator independently of the render path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn debug_dump_scene(scene: *mut std::ffi::c_void) {
    if scene.is_null() {
        return;
    }
    let Some(wm) = RENDERER.get() else {
        return;
    };
    let scene = unsafe { &*(scene as *const wgpu_mc::mc::Scene) };
    let device = &wm.gpu.device;
    log::info!(
        "mesh dump: {} sections, size {} bytes",
        scene.section_storage.iter().count(),
        scene.chunk_buffer.buffer.size()
    );
    for (pos, section) in scene.section_storage.iter() {
        for (layer_index, layer) in section.layers.iter().enumerate() {
            let Some(layer) = layer else {
                continue;
            };
            let words = (layer.vertex_range.end - layer.vertex_range.start) as u64;
            if words == 0 {
                continue;
            }
            let bytes = words * 4;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mesh dump staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(
                &scene.chunk_buffer.buffer,
                layer.vertex_range.start as u64 * 4,
                &staging,
                0,
                bytes,
            );
            wm.gpu.queue.submit(Some(encoder.finish()));
            let slice = staging.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            if receiver.recv().ok().and_then(Result::ok).is_none() {
                continue;
            }
            let Ok(data) = slice.get_mapped_range() else {
                continue;
            };
            let mut min = [i32::MAX; 3];
            let mut max = [i32::MIN; 3];
            let mut zero = 0usize;
            let mut first = [0i32; 3];
            let mut vertices = 0usize;
            for chunk in data.chunks_exact(16) {
                let w0 = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                let mut x = (w0 & 0xff) as i32;
                let mut y = ((w0 >> 8) & 0xff) as i32;
                let mut z = ((w0 >> 16) & 0xff) as i32;
                let flags = (w0 >> 24) & 0x7;
                if flags & 1 != 0 {
                    x = 256;
                }
                if flags & 2 != 0 {
                    y = 256;
                }
                if flags & 4 != 0 {
                    z = 256;
                }
                if vertices == 0 {
                    first = [x, y, z];
                }
                vertices += 1;
                if x == 0 && y == 0 && z == 0 {
                    zero += 1;
                }
                min[0] = min[0].min(x);
                min[1] = min[1].min(y);
                min[2] = min[2].min(z);
                max[0] = max[0].max(x);
                max[1] = max[1].max(y);
                max[2] = max[2].max(z);
            }
            drop(data);
            staging.unmap();
            // Validate the index buffer too: indices must be layer-local and
            // below the section's vertex count.
            let index_count = (layer.index_range.end - layer.index_range.start) as u64;
            let mut index_max = 0u32;
            let mut index_min = u32::MAX;
            let mut first_indices = [0u32; 6];
            if index_count != 0 {
                let bytes = index_count * 4;
                let stash = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mesh dump indices"),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(
                    &scene.chunk_buffer.buffer,
                    layer.index_range.start as u64 * 4,
                    &stash,
                    0,
                    bytes,
                );
                wm.gpu.queue.submit(Some(encoder.finish()));
                let slice = stash.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                if receiver.recv().ok().and_then(Result::ok).is_some() {
                    if let Ok(data) = slice.get_mapped_range() {
                        for (i, chunk) in data.chunks_exact(4).enumerate() {
                            let value = u32::from_le_bytes(chunk.try_into().unwrap());
                            if i < first_indices.len() {
                                first_indices[i] = value;
                            }
                            index_min = index_min.min(value);
                            index_max = index_max.max(value);
                        }
                    }
                    stash.unmap();
                }
            }
            let vert_limit = vertices as u32;
            log::info!(
                "mesh {pos:?} layer {layer_index}: verts={vertices} zero={zero} indices={index_count} imin={index_min} imax={index_max} invalid={} firstI={first_indices:?} local16={min:?}..{max:?} first={first:?} world=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})",
                index_max >= vert_limit && index_count != 0,
                pos.x as f32 * 16.0 + min[0] as f32 / 16.0,
                pos.y as f32 * 16.0 + min[1] as f32 / 16.0,
                pos.z as f32 * 16.0 + min[2] as f32 / 16.0,
                pos.x as f32 * 16.0 + max[0] as f32 / 16.0,
                pos.y as f32 * 16.0 + max[1] as f32 / 16.0,
                pos.z as f32 * 16.0 + max[2] as f32 / 16.0,
            );
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn set_animation_time(scene: *mut std::ffi::c_void, time: f32) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    scene.animation_time = time.max(0.0);
}

#[unsafe(no_mangle)]
pub extern "C" fn set_scene_camera_pos(scene: *mut std::ffi::c_void, x: i32, z: i32) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    let pos = glam::ivec2(x, z);
    if scene.camera_section_pos != pos {
        scene.camera_section_pos = pos;
        // Free buffer ranges for sections that left the view distance; without
        // this the shared section buffer fills up after the player moves.
        scene.section_storage.trim(pos);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn reload_scene_storage(scene: *mut std::ffi::c_void, width: i32) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    // A view-distance change must not drop already-meshed sections or the
    // pending mesher queue: Minecraft will not recompile chunks that are still
    // loaded, so clearing them makes sections disappear permanently until the
    // player moves. `trim` (driven by the camera position each frame) frees
    // the ranges that leave the new view distance instead.
    log::info!(
        "reload_scene_storage: width {width}, keeping {} sections",
        scene.section_storage.iter().count()
    );
    scene.section_storage.set_width(width);
}

#[unsafe(no_mangle)]
pub extern "C" fn resize_scene(scene: *mut std::ffi::c_void, width: u32, height: u32) {
    if scene.is_null() {
        return;
    }
    let Some(wm) = RENDERER.get() else {
        return;
    };
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    scene.resize_depth_texture(wm, width.max(1), height.max(1));
}
