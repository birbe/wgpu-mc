use crate::rp;
use crate::{BLITTER, CLEAR_COLOR_PIPELINE, MinecraftResourceManagerAdapter, RENDERER};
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
    self, Extent3d, Limits, Operations, Origin3d, SurfaceTexture, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo,
};
use wgpu_mc::{Gpu, WmRenderer};

type BeltAllocation = (wgpu::Buffer, u64, u64);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn configure_surface(
    wm: &WmRenderer,
    width: u32,
    height: u32,
    present_mode: u32,
) {
    let lock = wm.gpu.surface.lock();
    let surface = lock.as_ref().unwrap();

    surface.configure(
        &wm.gpu.device,
        &wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: wgpu::TextureFormat::Bgra8Unorm,
            width,
            height,
            present_mode: match present_mode {
                0 => wgpu::PresentMode::Immediate,
                1 => wgpu::PresentMode::Mailbox,
                2 => wgpu::PresentMode::Fifo,
                3 => wgpu::PresentMode::FifoRelaxed,
                _ => wgpu::PresentMode::Fifo,
            },
            desired_maximum_frame_latency: 0,
            alpha_mode: Default::default(),
            view_formats: vec![wgpu::TextureFormat::Bgra8Unorm],
            color_space: Default::default(),
        },
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_surface(wm: &WmRenderer) {
    wm.gpu.surface.lock().take();
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn create_device(mut env: JNIEnv, _: JClass) -> jlong {
    let _ = env_logger::builder().parse_default_env().try_init();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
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

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::DEPTH_CLIP_CONTROL
            | wgpu::Features::IMMEDIATES
            | wgpu::Features::CLEAR_TEXTURE,
        required_limits: Limits {
            max_bind_groups: adapter.limits().max_bind_groups,
            ..adapter.limits()
        },
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .unwrap();

    let gpu = Gpu {
        instance,
        adapter,
        surface: Mutex::new(None),
        device,
        queue,
    };

    let wgpu_native_class = env.find_class("dev/birb/wgpu/rust/WgpuNative").unwrap();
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
    drop(BLITTER.set((blitter, sampler)));

    wm.init();
    let _ = RENDERER.set(wm);
    let wm = RENDERER.get().unwrap();
    crate::application::load_shaders(wm);

    wm as *const WmRenderer as usize as jlong
}

#[unsafe(no_mangle)]
pub extern "C" fn create_scene(wm: &WmRenderer, width: u32, height: u32) -> *mut std::ffi::c_void {
    Box::into_raw(Box::new(wgpu_mc::mc::Scene::new(
        wm,
        Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
    ))) as *mut std::ffi::c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_scene(scene: *mut std::ffi::c_void) {
    if !scene.is_null() {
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

    #[cfg(not(windows))]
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
pub extern "C" fn clear_depth_texture(encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
    encoder.clear_texture(
        texture,
        &wgpu::ImageSubresourceRange {
            aspect: Default::default(),
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        },
    );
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

    pass.set_pipeline(CLEAR_COLOR_PIPELINE.get().unwrap());
    pass.set_immediates(0, &col.to_ne_bytes());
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
    Box::new(StagingBelt::new(wm.gpu.device.clone(), 1024))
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
    wm.gpu
        .queue
        .write_buffer(buffer, start, std::slice::from_raw_parts(data, length as _));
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

#[unsafe(no_mangle)]
pub extern "C" fn present_surface(wm: &WmRenderer, surface_texture: Box<SurfaceTexture>) {
    wm.gpu.queue.present(*surface_texture);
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
    let buffer_size = buffer.size();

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
        unsafe { std::slice::from_raw_parts(source, source_size as _) },
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(destination.format().block_copy_size(None).unwrap() * width),
            rows_per_image: Some(height),
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn submit_command_encoder(wm: &WmRenderer, encoder: Box<wgpu::CommandEncoder>) {
    wm.gpu.queue.submit([encoder.finish()]);
}

#[unsafe(no_mangle)]
pub extern "C" fn blit_from_texture(
    wm: &WmRenderer,
    texture_view: &wgpu::TextureView,
    surface_texture: &SurfaceTexture,
) {
    let (blitter, sampler) = BLITTER.get().unwrap();

    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

    let surface_view = surface_texture
        .texture
        .create_view(&wgpu::TextureViewDescriptor {
            label: None,
            format: Some(wgpu::TextureFormat::Bgra8Unorm),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
            aspect: Default::default(),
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

    drop(pass);

    wm.gpu.queue.submit([encoder.finish()]);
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
    });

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
    wm.submit_chunk_updates(scene);
    if let Some(graph) = crate::RENDER_GRAPH.get() {
        graph.lock().render_terrain_into_pass(pass, scene);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn set_scene_camera_pos(scene: *mut std::ffi::c_void, x: i32, z: i32) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    scene.camera_section_pos = glam::ivec2(x, z);
}

#[unsafe(no_mangle)]
pub extern "C" fn reload_scene_storage(scene: *mut std::ffi::c_void, width: i32) {
    if scene.is_null() {
        return;
    }
    let scene = unsafe { &mut *(scene as *mut wgpu_mc::mc::Scene) };
    if let Some(wm) = RENDERER.get() {
        wm.mesher.clear(wm);
    }
    scene.section_storage.clear();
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
