//! Interactive occlusion test viewer.
//!
//! Loads the `occlusion` world save (a large quartz wall), meshes the sections
//! around the player, and lets you fly around. Press `P` to pin the camera used
//! by the Hi-Z occlusion pass: you can then keep flying with the live camera
//! while the prepass / cull keeps using the pinned viewpoint, which makes it
//! easy to see what the occlusion pass is removing.

mod world;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::cast_slice;
use glam::{IVec2, IVec3, Mat4, Vec3, ivec3};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, WindowEvent};
use winit::window::CursorGrabMode;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::{Window, WindowId};

use wgpu_mc::mc::Scene;
use wgpu_mc::mc::block::{BlockstateKey, ChunkBlockState};
use wgpu_mc::mc::chunk::{BlockStateProvider, LightLevel, bake_section};
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::render::graph::{RenderGraph, ResourceBacking, set_camera_matrix};
use wgpu_mc::render::shaderpack::ShaderPackConfig;
use wgpu_mc::wgpu::{self, BufferBindingType};
use wgpu_mc::{Gpu, WmRenderer};

use world::{Spawn, World};

const DEFAULT_SAVE: &str = "../../fabric/run/saves/occlusion";

struct DemoResources;

impl ResourceProvider for DemoResources {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let (namespace, path) = id.0.split_once(':').unwrap_or(("minecraft", &id.0));
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("res")
            .join(if namespace == "wgpu_mc" {
                "wgpu_mc"
            } else {
                "assets"
            });
        let base = if namespace == "wgpu_mc" {
            base
        } else {
            base.join(namespace)
        };
        std::fs::read(base.join(path)).ok()
    }
}

/// Meshes one section of the loaded world. `local` coordinates are relative to
/// the section, matching `ChunkMeshInput::capture`.
struct SectionProvider<'a> {
    world: &'a World,
    keys: &'a [Option<u16>],
    section: IVec3,
}

impl SectionProvider<'_> {
    fn key(&self, local: IVec3) -> Option<u16> {
        let pos = self.section * 16 + local;
        let index = self.world.block_index_at(pos)? as usize;
        self.keys.get(index).copied().flatten()
    }

    fn non_empty(&self) -> bool {
        let Some(section) = self.world.section(self.section) else {
            return false;
        };
        section
            .blocks
            .iter()
            .any(|index| self.keys.get(*index as usize).copied().flatten().is_some())
    }
}

impl BlockStateProvider for SectionProvider<'_> {
    fn get_state(&self, local: IVec3) -> ChunkBlockState {
        match self.key(local) {
            Some(block) => ChunkBlockState::State(BlockstateKey { block, augment: 0 }),
            None => ChunkBlockState::Air,
        }
    }

    fn get_light_level(&self, _pos: IVec3) -> LightLevel {
        LightLevel::from_sky_and_block(15, 0)
    }

    fn is_section_empty(&self, _rel_pos: IVec3) -> bool {
        !self.non_empty()
    }

    fn get_block_color(&self, _pos: IVec3, _tint_index: i32) -> u32 {
        0xffff_ffff
    }
}

#[derive(Clone, Copy)]
struct Camera {
    pos: Vec3,
    yaw: f32,
    pitch: f32,
}

impl Camera {
    fn from_spawn(spawn: &Spawn) -> Self {
        Self {
            pos: spawn.pos,
            yaw: spawn.yaw.to_radians(),
            pitch: spawn.pitch.to_radians(),
        }
    }

    fn section(&self) -> IVec2 {
        IVec2::new(
            (self.pos.x.floor() as i32).div_euclid(16),
            (self.pos.z.floor() as i32).div_euclid(16),
        )
    }

    fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-sy * cp, -sp, cy * cp).normalize()
    }

    /// View is built in the camera-section frame, matching the shader.
    fn matrices(&self, aspect: f32) -> (Mat4, Mat4) {
        let section = self.section();
        let eye = Vec3::new(
            self.pos.x - (section.x * 16) as f32,
            self.pos.y,
            self.pos.z - (section.y * 16) as f32,
        );
        let view = Mat4::look_to_rh(eye, self.forward(), Vec3::Y);
        (view, reversed_perspective(70f32.to_radians(), aspect, 0.05, 512.0))
    }
}

/// Near = 1, far = 0 (matching the engine's reversed-Z terrain pass).
fn reversed_perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let projection = Mat4::perspective_rh(fov_y, aspect, near, far);
    let flip = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
    ]);
    flip * projection
}

fn matrix_bytes(matrix: &Mat4) -> [u8; 64] {
    let mut bytes = [0u8; 64];
    bytes.copy_from_slice(cast_slice(&matrix.to_cols_array()));
    bytes
}

fn write_matrix(graph: &RenderGraph, wm: &WmRenderer, name: &str, matrix: &Mat4) {
    if let Some(ResourceBacking::Buffer(buffer, _)) = graph.resources.get(name) {
        wm.gpu.queue.write_buffer(buffer, 0, &matrix_bytes(matrix));
    }
}

struct AppState {
    /// Whether the window currently has focus (raw mouse deltas apply only
    /// while focused, since device events arrive window-independent).
    focused: bool,
    wm: Arc<WmRenderer>,
    window: Arc<Window>,
    graph: RenderGraph,
    scene: Scene,
    surface: Arc<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    camera: Camera,
    saved_camera: Option<Camera>,
    keys: HashSet<KeyCode>,
    last_frame: Instant,
    frame: u64,
    /// Fullscreen quad (clip-space) for the debug depth blit.
    quad_buffer: wgpu::Buffer,
}

impl AppState {
    fn caption(&self) -> String {
        let mode = if self.saved_camera.is_some() {
            "occlusion camera PINNED (P to update)"
        } else {
            "occlusion camera = live (P to pin)"
        };
        format!(
            "wgpu-mc occlusion test — {mode} — WASD move, mouse look, Space/Ctrl up/down"
        )
    }

    fn update_camera(&mut self, dt: f32) {
        let fast = self.keys.contains(&KeyCode::ShiftLeft);
        let speed = if fast { 48.0 } else { 14.0 } * dt;
        let (sy, cy) = self.camera.yaw.sin_cos();
        let forward = Vec3::new(-sy, 0.0, cy);
        let right = Vec3::new(cy, 0.0, sy);
        if self.keys.contains(&KeyCode::KeyW) {
            self.camera.pos += forward * speed;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            self.camera.pos -= forward * speed;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            self.camera.pos -= right * speed;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            self.camera.pos += right * speed;
        }
        if self.keys.contains(&KeyCode::Space) {
            self.camera.pos.y += speed;
        }
        if self.keys.contains(&KeyCode::ControlLeft) {
            self.camera.pos.y -= speed;
        }
    }

    fn prepare(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.update_camera(dt);

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let (live_view, live_projection) = self.camera.matrices(aspect);
        let live_section = self.camera.section();

        // The occlusion pass can use a pinned camera. Both the global culling
        // matrices and the graph's uniform matrices must describe that camera,
        // because the prepass rasterises with the graph pipeline.
        let occlusion_camera = self.saved_camera.unwrap_or(self.camera);
        let (occ_view, occ_projection) = match self.saved_camera {
            Some(camera) => camera.matrices(aspect),
            None => (live_view, live_projection),
        };
        let occ_section = occlusion_camera.section();
        self.scene.camera_section_pos = occ_section;
        write_matrix(&self.graph, &self.wm, "@mat4_view", &occ_view);
        write_matrix(&self.graph, &self.wm, "@mat4_perspective", &occ_projection);
        set_camera_matrix(2, occ_view.to_cols_array());
        set_camera_matrix(0, occ_projection.to_cols_array());
        self.scene.sync_mesh_shader(&self.wm);
        self.frame += 1;

        // Restore the live camera for the actual draw.
        self.scene.camera_section_pos = live_section;
        write_matrix(&self.graph, &self.wm, "@mat4_view", &live_view);
        write_matrix(&self.graph, &self.wm, "@mat4_perspective", &live_projection);
        write_matrix(&self.graph, &self.wm, "@mat4_model", &Mat4::IDENTITY);
        set_camera_matrix(2, live_view.to_cols_array());
        set_camera_matrix(0, live_projection.to_cols_array());
    }

    fn draw(&mut self, view: &wgpu::TextureView) {
        let depth = self
            .scene
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Frame sequence: depth prepass (last frame's visible sections) ->
        // Hi-Z build -> occlusion pass (full redraw + visibility update) ->
        // visibility swap. previousVisibility starts empty, so the first frame
        // rejects everything; the occlusion pass repopulates visibility and
        // the terrain appears on the next frame.
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let (view_mat, projection) = self.camera.matrices(aspect);
        // The task/mesh shaders consume a single world->clip matrix
        // (camera-relative positions come from subtracting cameraSection).
        let view_projection = projection * view_mat;
        if let Some(mesh_shader) = &mut self.scene.mesh_shader {
            mesh_shader.sync_hiz_to(&self.wm.gpu, &self.scene.depth_texture);
            mesh_shader.write_frame_params(
                &self.wm.gpu.queue,
                view_projection,
                self.scene.camera_section_pos,
                self.scene.section_table.max_quads().div_ceil(32).max(1),
            );
            mesh_shader.clear_rejected(&self.wm.gpu.queue);
        }
        let mut encoder = self
            .wm
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("depth prepass + hi-z build"),
            });
        {
            // Depth-only pass: the slang task/mesh shader rasterises the
            // sections that were visible last frame into the depth attachment.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain depth (mesh tasks)"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.graph
                .render_terrain_into_pass_named(&self.wm, &mut pass, &self.scene, "terrain_depth");
        }
        if let Some(mesh_shader) = &self.scene.mesh_shader {
            mesh_shader.build_hiz(&self.wm.gpu, &mut encoder);
        }
        // Submit the prepass and Hi-Z build as their own command buffer so the
        // occlusion pass cannot be scheduled before the chain is written.
        self.wm.gpu.queue.submit([encoder.finish()]);

        let mut encoder = self
            .wm
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("occlusion pass + depth debug"),
            });
        {
            // Occlusion pass: Hi-Z test every section and record visibility.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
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
            self.graph
                .render_terrain_into_pass_named(&self.wm, &mut pass, &self.scene, "occlusion");
        }
        if let Some(mesh_shader) = &self.scene.mesh_shader {
            mesh_shader.finish_frame(&mut encoder);
        }
        {
            // Color pass: visualise the depth buffer until the slang mesh
            // shaders grow a fragment stage.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("depth debug blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.55,
                            g: 0.72,
                            b: 0.92,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.graph.render_debug_quad_into_pass(
                &mut pass,
                "debug_depth",
                &self.quad_buffer,
                6,
            );
        }
        self.wm.gpu.queue.submit([encoder.finish()]);
    }

    fn render(&mut self) {
        self.prepare();
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.wm.gpu.device, &self.config);
                return;
            }
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.draw(&view);
        self.wm.gpu.queue.present(frame);
    }

    /// Offscreen one-shot render, used to check the demo without a surface.
    fn shot(&mut self, path: &std::path::Path) {
        if let Ok(back) = std::env::var("WGPU_MC_SHOT_BACK") {
            let back: f32 = back.parse().unwrap_or(0.0);
            self.camera.pos.z -= back;
            self.camera.pos.y += back * 0.2;
        }
        // The first pass populates the visible list that the next prepass
        // draws; the second (and third) exercise the real Hi-Z chain.
        self.prepare();
        self.prepare();
        self.prepare();
        let width = self.config.width;
        let height = self.config.height;
        let texture = self.wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("demo shot"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        // Frame 1 has no previous visibility (everything rejected); frames 2-3
        // exercise the occlusion pass -> prepass cycle.
        self.draw(&view);
        self.draw(&view);
        self.draw(&view);

        let padded = (width * 4).div_ceil(256) * 256;
        let readback = self.wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo shot readback"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .wm
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.wm.gpu.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.wm.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if receiver.recv().ok().and_then(Result::ok).is_none() {
            return;
        }
        let data = slice.get_mapped_range().expect("shot map");
        let mut ppm = Vec::with_capacity((width * height * 3) as usize + 32);
        ppm.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
        let mut lit = 0usize;
        for y in 0..height {
            let row = &data[(y * padded) as usize..];
            for x in 0..width {
                let p = &row[(x * 4) as usize..];
                let (b, g, r) = (p[0], p[1], p[2]);
                if !(b == 235 && g == 184 && r == 140) {
                    lit += 1;
                }
                ppm.extend_from_slice(&[r, g, b]);
            }
        }
        drop(data);
        readback.unmap();
        std::fs::write(path, &ppm).expect("write shot");
        eprintln!(
            "wrote {} ({lit} non-sky pixels of {})",
            path.display(),
            width * height
        );
    }
}

struct App {
    state: Option<AppState>,
    save: PathBuf,
    radius: i32,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("wgpu-mc occlusion test")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
                )
                .expect("window"),
        );

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });
        // `window` is stored in AppState for the lifetime of the surface, so the
        // raw handles stay valid.
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(
                window
                    .display_handle()
                    .expect("display handle")
                    .as_raw(),
            ),
            raw_window_handle: window.window_handle().expect("window handle").as_raw(),
        };
        let surface: Arc<wgpu::Surface<'static>> = Arc::new(
            unsafe { instance.create_surface_unsafe(target) }.expect("surface"),
        );
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: Default::default(),
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let mut features = wgpu::Features::IMMEDIATES
            | wgpu::Features::EXPERIMENTAL_MESH_SHADER
            | wgpu::Features::PASSTHROUGH_SHADERS;
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        } else {
            eprintln!("warning: adapter lacks read-write storage textures; occlusion will be disabled");
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wgpu-mc occlusion demo"),
            required_features: features,
            required_limits: adapter.limits(),
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            default_queue: wgpu::QueueDescriptor { label: None },
            memory_hints: Default::default(),
            trace: Default::default(),
        }))
        .expect("device");
        device.on_uncaptured_error(Arc::new(|error| eprintln!("wgpu error: {error}")));

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|format| *format == wgpu::TextureFormat::Bgra8Unorm)
            .or_else(|| caps.formats.iter().copied().find(|f| {
                !matches!(
                    f,
                    wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                )
            }))
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let gpu = Arc::new(Gpu {
            instance,
            adapter,
            surface: parking_lot::Mutex::new(Some(Arc::clone(&surface))),
            device,
            queue,
        });
        let wm = Arc::new(WmRenderer::new(gpu, Arc::new(DemoResources)));
        wm.init();

        eprintln!("loading world from {}", self.save.display());
        let (world, spawn) = world::load_world(&self.save, self.radius).expect("world load");
        let mut names = Vec::new();
        for name in &world.palette {
            if name != "minecraft:air" && !names.contains(name) {
                names.push(name.clone());
            }
        }
        let paths = names
            .iter()
            .map(|name| {
                let path = name.strip_prefix("minecraft:").unwrap_or(name);
                ResourcePath(format!("minecraft:blockstates/{path}.json"))
            })
            .collect::<Vec<_>>();
        let manager = wm.mc.build_blocks(
            &wm,
            names
                .iter()
                .map(|name| name.as_str())
                .zip(paths.iter()),
        );
        let keys = world
            .palette
            .iter()
            .map(|name| match name.as_str() {
                "minecraft:air"
                | "minecraft:cave_air"
                | "minecraft:void_air"
                | "minecraft:structure_void" => None,
                _ => manager.block_index(name),
            })
            .collect::<Vec<_>>();
        wm.mc.set_block_manager(manager);

        let mut scene = Scene::new(
            &wm,
            wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
        );
        scene.section_storage.set_width(self.radius);
        scene.hiz_debug = true;

        let mut sections = Vec::new();
        for (chunk_pos, chunk) in &world.chunks {
            for &section_y in chunk.sections.keys() {
                let pos = ivec3(chunk_pos.x, section_y, chunk_pos.y);
                let provider = SectionProvider {
                    world: &world,
                    keys: &keys,
                    section: pos,
                };
                if provider.non_empty() {
                    sections.push(pos);
                }
            }
        }
        eprintln!("meshing {} sections", sections.len());
        let bake_start = Instant::now();
        for pos in &sections {
            let provider = SectionProvider {
                world: &world,
                keys: &keys,
                section: *pos,
            };
            bake_section(*pos, &wm, &provider);
        }
        wm.finish_chunk_updates(&mut scene);
        eprintln!(
            "meshed {} sections in {:?}",
            sections.len(),
            bake_start.elapsed()
        );

        let manifest_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("res/wgpu_mc/graph_viewer.yaml");
        let manifest = std::fs::read_to_string(&manifest_path)
            .unwrap_or_else(|_| panic!("{} is missing", manifest_path.display()));
        let shader_pack: ShaderPackConfig =
            serde_yaml::from_str(&manifest).expect("graph_viewer.yaml");
        let mut resources = HashMap::new();
        for name in ["@mat4_model", "@mat4_view", "@mat4_perspective"] {
            let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            resources.insert(
                name.to_string(),
                ResourceBacking::Buffer(Arc::new(buffer), BufferBindingType::Uniform),
            );
        }
        // The scene's depth texture, bound so the debug blit can display what
        // the mesh-shader prepass wrote.
        resources.insert(
            "@texture_depth_debug".to_string(),
            ResourceBacking::Texture2D(Arc::new(wgpu_mc::texture::TextureAndView {
                view: scene
                    .depth_texture
                    .create_view(&wgpu::TextureViewDescriptor::default()),
                texture: scene.depth_texture.clone(),
                format: wgpu::TextureFormat::Depth32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            })),
        );
        let graph = RenderGraph::new(
            &wm,
            shader_pack,
            resources,
            None,
            None,
            config.format,
            wgpu::TextureFormat::Depth32Float,
            wgpu::CompareFunction::GreaterEqual,
            wgpu::FrontFace::Ccw,
        );

        eprintln!(
            "terrain_depth pipeline: {}",
            graph.has_pipeline("terrain_depth")
        );
        // Fullscreen quad in clip space (two CCW triangles).
        let quad_verts: [[f32; 2]; 6] = [
            [-1.0, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
        ];
        let quad_buffer = wm
            .gpu
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("debug quad"),
                size: std::mem::size_of_val(&quad_verts) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
        quad_buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("quad buffer map")
            .copy_from_slice(bytemuck::cast_slice(&quad_verts));
        quad_buffer.unmap();
        let camera = Camera::from_spawn(&spawn);
        eprintln!(
            "spawn at {:?} yaw={} pitch={} (world: {})",
            camera.pos,
            camera.yaw.to_degrees(),
            camera.pitch.to_degrees(),
            self.save.display()
        );
        eprintln!("controls: WASD move, arrows look, Space/Ctrl up/down, P pin occlusion camera");

        self.state = Some(AppState {
            wm,
            window: window.clone(),
            graph,
            scene,
            surface,
            config,
            camera,
            saved_camera: None,
            keys: HashSet::new(),
            focused: false,
            last_frame: Instant::now(),
            frame: 0,
            quad_buffer,
        });
        if let Some(state) = &self.state {
            state.window.set_title(&state.caption());
        }
        if let Ok(path) = std::env::var("WGPU_MC_SHOT") {
            if let Some(state) = &mut self.state {
                state.shot(std::path::Path::new(&path));
            }
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.config.width = size.width;
                    state.config.height = size.height;
                    state.surface.configure(&state.wm.gpu.device, &state.config);
                    state
                        .scene
                        .resize_depth_texture(&state.wm, size.width, size.height);
                    if let Some(mesh_shader) = &mut state.scene.mesh_shader {
                        mesh_shader.refresh_hiz_source(&state.wm.gpu, &state.scene.depth_texture);
                    }
                    // The old depth texture was destroyed; rebind the debug
                    // blit to the new one.
                    state.graph.update_texture_resource(
                        &state.wm.gpu.device,
                        "@texture_depth_debug",
                        ResourceBacking::Texture2D(Arc::new(
                            wgpu_mc::texture::TextureAndView {
                                view: state
                                    .scene
                                    .depth_texture
                                    .create_view(&wgpu::TextureViewDescriptor::default()),
                                texture: state.scene.depth_texture.clone(),
                                format: wgpu::TextureFormat::Depth32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                        )),
                    );
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: element,
                        ..
                    },
                ..
            } => match element {
                ElementState::Pressed => {
                    if code == KeyCode::Escape {
                        // Toggle the mouse-look grab so the cursor can be
                        // used again (press Esc once more to re-grab).
                        if state.focused {
                            let _ = state.window.set_cursor_grab(CursorGrabMode::None);
                            state.window.set_cursor_visible(true);
                            state.focused = false;
                        } else {
                            let _ = state.window.set_cursor_grab(CursorGrabMode::Locked);
                            state.window.set_cursor_visible(false);
                            state.focused = true;
                        }
                    }
                    if code == KeyCode::KeyP {
                        state.saved_camera = Some(state.camera);
                        eprintln!(
                            "pinned occlusion camera at {:?} (yaw {} pitch {})",
                            state.camera.pos,
                            state.camera.yaw.to_degrees(),
                            state.camera.pitch.to_degrees()
                        );
                        state.window.set_title(&state.caption());
                    }
                    state.keys.insert(code);
                }
                ElementState::Released => {
                    state.keys.remove(&code);
                }
            },
            WindowEvent::Focused(focused) => {
                // While focused, raw device mouse deltas drive the camera and
                // the cursor is hidden + dissociated (winit's Locked grab) so
                // it can't wander into other apps.
                state.focused = focused;
                if focused {
                    let _ = state.window.set_cursor_grab(CursorGrabMode::Locked);
                    state.window.set_cursor_visible(false);
                } else {
                    let _ = state.window.set_cursor_grab(CursorGrabMode::None);
                    state.window.set_cursor_visible(true);
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _id: DeviceId,
        event: DeviceEvent,
    ) {
        // Raw mouse motion: independent of cursor position, window bounds and
        // the pointer-association grab, so it never stalls the way
        // CursorMoved does once the hidden CG cursor leaves the window.
        let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (self.state.as_mut(), event)
        else {
            return;
        };
        if !state.focused {
            return;
        }
        const SENSITIVITY: f32 = 0.0025;
        state.camera.yaw += dx as f32 * SENSITIVITY;
        state.camera.pitch += dy as f32 * SENSITIVITY;
        state.camera.pitch = state.camera.pitch.clamp(-1.55, 1.55);
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &mut self.state {
            state.render();
        }
    }
}

fn main() {
    env_logger::init();
    let save = std::env::var_os("WGPU_MC_WORLD")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_SAVE)
        });
    let radius = std::env::var("WGPU_MC_VIEW_DISTANCE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        state: None,
        save,
        radius,
    };
    event_loop.run_app(&mut app).expect("event loop run");
}
