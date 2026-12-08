//! Minecraft-style terrain shader playground.
//!
//! Loads the bundled POC world (all three dimensions), meshes the sections
//! around the spawn, and renders terrain through the engine's task/mesh
//! pipeline. An egui HUD switches dimensions, scrubs the time of day (which
//! regenerates the lightmap) and hot-reloads `graph_viewer.yaml` plus the WGSL
//! fragment shaders.

mod hud;
mod lightmap;
mod world;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::cast_slice;
use glam::{IVec2, IVec3, Mat4, Vec3, ivec3};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::CursorGrabMode;
use winit::window::{Window, WindowId};

use wgpu_mc::graph::pack_config::ShaderPackConfig;
use wgpu_mc::graph::{RenderGraph, ResourceBacking, set_camera_matrix};
use wgpu_mc::mc::Scene;
use wgpu_mc::mc::block::{BlockstateKey, ChunkBlockState};
use wgpu_mc::mc::chunk::{BlockStateProvider, FLUID_NONE, LightLevel, bake_section};
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::wgpu::{self, BufferBindingType};
use wgpu_mc::{Gpu, WmRenderer};

use hud::Hud;
use world::{Dimension, Spawn, World};

const DEMO_WORLD: &str = "res/demo_world";
const DEFAULT_TIME_OF_DAY: f32 = 6000.0;

struct DemoResources;

impl ResourceProvider for DemoResources {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let (namespace, path) = id.0.split_once(':').unwrap_or(("minecraft", &id.0));
        // Slang-generated mesh shaders live in the engine's gen directory on
        // the demo's filesystem; the Fabric build copies them into resources.
        if namespace == "wgpu_mc"
            && path.starts_with("shaders/")
            && (path.ends_with(".spv") || path.ends_with(".msl"))
        {
            let generated = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../wgpu-mc/shaders/gen")
                .join(&path["shaders/".len()..]);
            if generated.is_file() {
                return std::fs::read(generated).ok();
            }
        }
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

    fn block_name(&self, pos: IVec3) -> &str {
        self.world.block_name_at(pos).unwrap_or("minecraft:air")
    }
}

fn parse_dimension(name: &str) -> Option<Dimension> {
    match name.to_ascii_lowercase().as_str() {
        "nether" | "the_nether" => Some(Dimension::Nether),
        "end" | "the_end" => Some(Dimension::End),
        "overworld" => Some(Dimension::Overworld),
        _ => None,
    }
}

fn is_air_block(name: &str) -> bool {
    matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air" | "minecraft:structure_void"
    )
}

/// Which vanilla tint slot a block uses. The engine only passes the model's
/// `tintindex`, so the block name is resolved here to distinguish grass from
/// leaves and water.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TintKind {
    Grass,
    Foliage,
    Water,
    None,
}

fn tint_kind(name: &str) -> TintKind {
    let name = name.strip_prefix("minecraft:").unwrap_or(name);
    if name.contains("leaves") || name == "vine" || name == "lily_pad" {
        TintKind::Foliage
    } else if matches!(
        name,
        "grass_block"
            | "grass"
            | "short_grass"
            | "tall_grass"
            | "fern"
            | "large_fern"
            | "sugar_cane"
            | "potted_fern"
            | "oak_sapling"
            | "spruce_sapling"
            | "birch_sapling"
            | "jungle_sapling"
            | "acacia_sapling"
            | "dark_oak_sapling"
    ) {
        TintKind::Grass
    } else if matches!(
        name,
        "water"
            | "flowing_water"
            | "bubble_column"
            | "seagrass"
            | "tall_seagrass"
            | "kelp"
            | "kelp_plant"
    ) {
        TintKind::Water
    } else {
        TintKind::None
    }
}

impl BlockStateProvider for SectionProvider<'_> {
    fn get_state(&self, local: IVec3) -> ChunkBlockState {
        match self.key(local) {
            Some(block) => {
                // End rods are the only generated blocks with a directional
                // variant; the engine otherwise addresses variant 0 (sorted
                // alphabetically, which is the down-facing rod). Use the
                // upright model for the placeholder End scene.
                let augment = match self.block_name(self.section * 16 + local) {
                    "minecraft:end_rod" => 4,
                    _ => 0,
                };
                ChunkBlockState::State(BlockstateKey { block, augment })
            }
            None => ChunkBlockState::Air,
        }
    }

    fn get_light_level(&self, local: IVec3) -> LightLevel {
        let pos = self.section * 16 + local;
        match self.world.light_at(pos) {
            Some((sky, block)) => LightLevel::from_sky_and_block(sky, block),
            // Missing neighbour: match the engine halo default (air + full sky).
            None => LightLevel::from_sky_and_block(15, 0),
        }
    }

    fn is_section_empty(&self, _rel_pos: IVec3) -> bool {
        !self.non_empty()
    }

    fn get_block_color(&self, pos: IVec3, _tint_index: i32) -> u32 {
        let kind = tint_kind(self.block_name(pos));
        let biome = self.world.biome_tint(pos);
        match kind {
            TintKind::Grass => biome.grass_color(),
            TintKind::Foliage => biome.foliage_color(),
            TintKind::Water => biome.water_color(),
            TintKind::None => 0x00ff_ffff,
        }
    }

    fn get_fluid(&self, local: IVec3) -> u8 {
        self.world.fluid_at(self.section * 16 + local)
    }

    fn get_fluid_tint(&self, local: IVec3) -> u32 {
        let pos = self.section * 16 + local;
        match self.world.fluid_at(pos) {
            FLUID_NONE => 0x00ff_ffff,
            _ => self.world.biome_tint(pos).water_color(),
        }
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
        (
            view,
            reversed_perspective(70f32.to_radians(), aspect, 0.05, 512.0),
        )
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

/// Mesh every non-empty section of a dimension into the scene. Switching
/// dimensions clears the scene first and replaces the mesh-shader renderer so
/// the visibility buffers start fresh.
fn mesh_dimension(
    wm: &WmRenderer,
    scene: &mut Scene,
    loaded: &LoadedDimension,
    radius: i32,
) -> usize {
    scene.mesh_shader = None;
    scene.section_storage.clear();
    scene.section_storage.set_width(radius);

    let mut sections = Vec::new();
    for (chunk_pos, chunk) in &loaded.world.chunks {
        for &section_y in chunk.sections.keys() {
            let pos = ivec3(chunk_pos.x, section_y, chunk_pos.y);
            let provider = SectionProvider {
                world: &loaded.world,
                keys: &loaded.keys,
                section: pos,
            };
            if provider.non_empty() {
                sections.push(pos);
            }
        }
    }

    let start = Instant::now();
    for pos in &sections {
        let provider = SectionProvider {
            world: &loaded.world,
            keys: &loaded.keys,
            section: *pos,
        };
        bake_section(*pos, wm, &provider);
    }
    wm.finish_chunk_updates(scene);
    eprintln!(
        "{}: meshed {} sections in {:?}",
        loaded.dimension.name(),
        sections.len(),
        start.elapsed()
    );
    sections.len()
}

/// Resources the demo supplies to `RenderGraph`. The engine adds the block
/// texture array and its sampler itself; we add the matrices the graph YAML
/// references plus the lightmap pair.
fn graph_resources(
    gpu: &Gpu,
    time_of_day: f32,
    dimension: Dimension,
) -> HashMap<String, ResourceBacking> {
    let mut resources = HashMap::new();
    for name in ["@mat4_model", "@mat4_view", "@mat4_perspective"] {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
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

    let lightmap_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("lightmap sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    });
    resources.insert(
        "@sampler_lightmap".to_string(),
        ResourceBacking::Sampler(Arc::new(lightmap_sampler)),
    );
    resources.insert(
        "@texture_lightmap".to_string(),
        ResourceBacking::Texture2D(Arc::new(lightmap::create(gpu, time_of_day, dimension))),
    );
    resources
}

struct HudInfo {
    dimension: Dimension,
    time_of_day: f32,
    chunks: usize,
    mesh_sections: usize,
    frame_ms: f64,
    radius: i32,
    status: String,
}

struct HudAction {
    dimension: Option<Dimension>,
    reload: bool,
    time_of_day: f32,
}

fn hud_ui(ctx: &egui::Context, info: &HudInfo) -> HudAction {
    let mut action = HudAction {
        dimension: None,
        reload: false,
        time_of_day: info.time_of_day,
    };
    egui::Window::new("Terrain shader playground")
        .default_pos([12.0, 12.0])
        .resizable(false)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.set_min_width(320.0);
            ui.horizontal(|ui| {
                for dimension in Dimension::ALL {
                    let selected = info.dimension == dimension;
                    if ui.selectable_label(selected, dimension.name()).clicked() {
                        action.dimension = Some(dimension);
                    }
                }
            });
            ui.separator();

            ui.label("Time of day");
            let mut time = info.time_of_day;
            ui.add(
                egui::Slider::new(&mut time, 0.0..=24000.0)
                    .show_value(false)
                    .trailing_fill(true),
            );
            let clock = {
                let hours = (time / 1000.0 + 6.0).rem_euclid(24.0);
                let hour = hours.floor() as u32;
                let minute = ((hours - hour as f32) * 60.0).floor() as u32;
                format!("{hour:02}:{minute:02}")
            };
            let phase = if time < 1000.0 || time >= 23000.0 {
                "sunrise"
            } else if time < 5000.0 {
                "morning"
            } else if time < 7000.0 {
                "noon"
            } else if time < 11500.0 {
                "afternoon"
            } else if time < 13000.0 {
                "sunset"
            } else if time < 18000.0 {
                "evening"
            } else {
                "night"
            };
            ui.label(format!("{clock} ({phase})"));
            action.time_of_day = time;

            if ui.button("Reload graph + shaders").clicked() {
                action.reload = true;
            }
            ui.separator();

            ui.label(format!(
                "{}: {} chunks, {} mesh sections",
                info.dimension.name(),
                info.chunks,
                info.mesh_sections
            ));
            ui.label(format!(
                "View distance {} chunks · {:.2} ms/frame",
                info.radius, info.frame_ms
            ));
            if !info.status.is_empty() {
                ui.colored_label(egui::Color32::LIGHT_BLUE, &info.status);
            }
            ui.separator();
            ui.label("Click the terrain to lock the mouse; Esc releases it.");
            ui.label("WASD / Space / Ctrl move · Shift fast · arrows look");
        });
    action
}

struct LoadedDimension {
    dimension: Dimension,
    world: World,
    spawn: Spawn,
    keys: Vec<Option<u16>>,
}

struct AppState {
    /// Whether the window currently has focus (raw mouse deltas apply only
    /// while focused, since device events arrive window-independent).
    focused: bool,
    /// True while the cursor is grabbed and raw mouse motion drives the camera.
    mouse_look: bool,
    /// Set by `WindowEvent::Occluded`; while true, skip rendering because
    /// `CAMetalLayer::nextDrawable` can block forever for an occluded window.
    occluded: bool,
    wm: Arc<WmRenderer>,
    window: Arc<Window>,
    graph: RenderGraph,
    scene: Scene,
    surface: Arc<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    camera: Camera,
    dimensions: Vec<LoadedDimension>,
    active_dimension: Dimension,
    mesh_sections: usize,
    time_of_day: f32,
    lightmap_time: f32,
    lightmap_dirty: bool,
    pending_dimension: Option<Dimension>,
    pending_reload: bool,
    status: String,
    hud: Hud,
    keys: HashSet<KeyCode>,
    last_frame: Instant,
    last_frame_ms: f64,
    /// When the last "previous frame time" line was printed to the console.
    last_frame_report: Instant,
    frame: u64,
    animation_time: f32,
    radius: i32,
}

impl AppState {
    fn caption(&self) -> String {
        format!(
            "wgpu-mc terrain playground — {} — click terrain for mouse look, Esc to release",
            self.active_dimension.name()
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
        let look_speed = 1.6 * dt;
        if self.keys.contains(&KeyCode::ArrowLeft) {
            self.camera.yaw -= look_speed;
        }
        if self.keys.contains(&KeyCode::ArrowRight) {
            self.camera.yaw += look_speed;
        }
        if self.keys.contains(&KeyCode::ArrowUp) {
            self.camera.pitch = (self.camera.pitch + look_speed).clamp(-1.55, 1.55);
        }
        if self.keys.contains(&KeyCode::ArrowDown) {
            self.camera.pitch = (self.camera.pitch - look_speed).clamp(-1.55, 1.55);
        }
    }

    fn set_mouse_look(&mut self, enabled: bool) {
        self.mouse_look = enabled;
        if enabled {
            let _ = self.window.set_cursor_grab(CursorGrabMode::Locked);
            self.window.set_cursor_visible(false);
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
            self.keys.clear();
        }
    }

    fn apply_pending_actions(&mut self) {
        if let Some(dimension) = self.pending_dimension.take() {
            self.switch_dimension(dimension);
        }
        if self.pending_reload {
            self.pending_reload = false;
            self.reload_graph();
        }
        if self.lightmap_dirty {
            self.refresh_lightmap();
        }
    }

    fn switch_dimension(&mut self, dimension: Dimension) {
        if dimension == self.active_dimension {
            return;
        }
        let index = dimension.index();
        let wm = Arc::clone(&self.wm);
        let sections = mesh_dimension(&wm, &mut self.scene, &self.dimensions[index], self.radius);
        self.mesh_sections = sections;
        self.active_dimension = dimension;
        self.camera = Camera::from_spawn(&self.dimensions[index].spawn);
        self.lightmap_dirty = true;
        let chunks = self.dimensions[index].world.chunks.len();
        self.status = if chunks == 0 {
            format!(
                "{}: no region data in the bundled save (empty scene)",
                dimension.name()
            )
        } else {
            format!(
                "switched to {}: {} chunks, {} mesh sections",
                dimension.name(),
                chunks,
                sections
            )
        };
        eprintln!(
            "switched to {}: spawn {:?}",
            dimension.name(),
            self.camera.pos
        );
        self.window.set_title(&self.caption());
    }

    fn refresh_lightmap(&mut self) {
        let texture = Arc::new(lightmap::create(
            &self.wm.gpu,
            self.time_of_day,
            self.active_dimension,
        ));
        self.graph.update_texture_resource(
            &self.wm.gpu.device,
            "@texture_lightmap",
            ResourceBacking::Texture2D(texture),
        );
        self.lightmap_time = self.time_of_day;
        self.lightmap_dirty = false;
    }

    fn reload_graph(&mut self) {
        let manifest_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("res/wgpu_mc/graph_viewer.yaml");
        let manifest = match std::fs::read_to_string(&manifest_path) {
            Ok(manifest) => manifest,
            Err(error) => {
                self.status = format!(
                    "reload failed: cannot read {}: {error}",
                    manifest_path.display()
                );
                eprintln!("{}", self.status);
                return;
            }
        };
        let shader_pack: ShaderPackConfig = match serde_yaml::from_str(&manifest) {
            Ok(config) => config,
            Err(error) => {
                self.status = format!("reload failed: graph_viewer.yaml: {error}");
                eprintln!("{}", self.status);
                return;
            }
        };
        let resources = graph_resources(&self.wm.gpu, self.time_of_day, self.active_dimension);
        let graph = RenderGraph::new(
            &self.wm,
            shader_pack,
            resources,
            None,
            None,
            self.config.format,
            wgpu::TextureFormat::Depth32Float,
            wgpu::CompareFunction::GreaterEqual,
            wgpu::FrontFace::Ccw,
        );
        let occlusion_ok = graph.has_pipeline("occlusion");
        let depth_ok = graph.has_pipeline("terrain_depth");
        let translucent_ok = graph.has_pipeline("terrain_translucent");
        if !occlusion_ok || !depth_ok {
            self.status = format!(
                "reload failed: pipelines (terrain_depth={depth_ok}, occlusion={occlusion_ok}, terrain_translucent={translucent_ok}); keeping previous graph"
            );
            eprintln!("{}", self.status);
            return;
        }
        self.graph = graph;
        self.status = "reloaded graph_viewer.yaml + WGSL shaders".to_string();
        eprintln!("{}", self.status);
    }

    fn prepare(&mut self) {
        let now = Instant::now();
        self.last_frame_ms = (now - self.last_frame).as_secs_f64() * 1000.0;
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.animation_time += dt * 20.0;
        self.last_frame = now;
        if now.duration_since(self.last_frame_report).as_secs_f32() >= 1.0 {
            self.last_frame_report = now;
            println!("frame time: {:.2} ms", self.last_frame_ms);
        }

        self.apply_pending_actions();
        self.update_camera(dt);

        let info = HudInfo {
            dimension: self.active_dimension,
            time_of_day: self.time_of_day,
            chunks: self.dimensions[self.active_dimension.index()]
                .world
                .chunks
                .len(),
            mesh_sections: self.mesh_sections,
            frame_ms: self.last_frame_ms,
            radius: self.radius,
            status: self.status.clone(),
        };
        let action = self.hud.run(
            &self.window,
            &self.wm.gpu.device,
            &self.wm.gpu.queue,
            [self.config.width, self.config.height],
            |ctx| hud_ui(ctx, &info),
        );
        if let Some(dimension) = action.dimension {
            self.pending_dimension = Some(dimension);
        }
        if action.reload {
            self.pending_reload = true;
        }
        if (action.time_of_day - self.time_of_day).abs() > 0.25 {
            self.time_of_day = action.time_of_day.rem_euclid(24000.0);
            self.lightmap_dirty = true;
        }

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let (live_view, live_projection) = self.camera.matrices(aspect);
        let live_section = self.camera.section();

        // The graph's own pipelines render with the live camera.
        self.scene.camera_section_pos = live_section;
        write_matrix(&self.graph, &self.wm, "@mat4_view", &live_view);
        write_matrix(&self.graph, &self.wm, "@mat4_perspective", &live_projection);
        write_matrix(&self.graph, &self.wm, "@mat4_model", &Mat4::IDENTITY);
        set_camera_matrix(2, live_view.to_cols_array());
        set_camera_matrix(0, live_projection.to_cols_array());
        self.scene.sync_mesh_shader(&self.wm);
        self.scene.animation_time = self.animation_time;
        self.wm.prepare_translucent(&mut self.scene);
        self.frame += 1;
    }

    fn draw(&mut self, view: &wgpu::TextureView, with_hud: bool) {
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
                self.animation_time,
            );
            mesh_shader.clear_rejected(&self.wm.gpu.queue);
        }
        let mut encoder =
            self.wm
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
            self.graph.render_terrain_into_pass_named(
                &self.wm,
                &mut pass,
                &self.scene,
                "terrain_depth",
            );
        }
        if let Some(mesh_shader) = &self.scene.mesh_shader {
            mesh_shader.build_hiz(&self.wm.gpu, &mut encoder);
        }
        // Submit the prepass and Hi-Z build as their own command buffer so the
        // occlusion pass cannot be scheduled before the chain is written.
        self.wm.gpu.queue.submit([encoder.finish()]);

        let mut encoder =
            self.wm
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("occlusion pass + depth debug"),
                });
        {
            // Occlusion pass: Hi-Z test every section, record visibility for
            // next frame, and draw the surviving solid/cutout geometry with
            // the WGSL fragment stage.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.014,
                            b: 0.022,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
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
            self.graph.render_terrain_into_pass_named(
                &self.wm,
                &mut pass,
                &self.scene,
                "occlusion",
            );
            self.graph.render_terrain_into_pass_named_layer(
                &self.wm,
                &mut pass,
                &self.scene,
                "terrain_translucent",
                Some(2),
            );
        }
        if let Some(mesh_shader) = &self.scene.mesh_shader {
            mesh_shader.finish_frame(&mut encoder);
        }
        if with_hud {
            // The egui renderer needs its buffers uploaded before the pass.
            let command_buffers =
                self.hud
                    .update_buffers(&self.wm.gpu.device, &self.wm.gpu.queue, &mut encoder);
            self.wm.gpu.queue.submit(command_buffers);
            {
                let mut pass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("egui HUD"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    })
                    .forget_lifetime();
                self.hud.render(&mut pass);
            }
        }
        self.wm.gpu.queue.submit([encoder.finish()]);
    }

    fn render(&mut self) {
        let trace = std::env::var_os("WGPU_MC_TRACE").is_some();
        if trace {
            eprintln!("render: prepare");
        }
        self.prepare();
        if trace {
            eprintln!("render: acquire");
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.wm.gpu.device, &self.config);
                return;
            }
            other => {
                if trace {
                    eprintln!("render: no frame: {other:?}");
                }
                return;
            }
        };
        if trace {
            eprintln!("render: acquired");
        }
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Debug escape hatch: skip the egui pass to isolate HUD/GPU issues.
        let with_hud = std::env::var_os("WGPU_MC_NO_HUD").is_none();
        self.draw(&view, with_hud);
        if trace {
            eprintln!("render: drawn");
        }
        self.wm.gpu.queue.present(frame);
        if trace {
            eprintln!("render: presented");
        }
    }

    /// Offscreen one-shot render, used to check the demo without a surface.
    fn shot(&mut self, path: &std::path::Path) {
        // Automated hooks that exercise the runtime reload/switch paths.
        if let Ok(dimension) = std::env::var("WGPU_MC_SWITCH_DIMENSION")
            && let Some(dimension) = parse_dimension(&dimension)
        {
            self.pending_dimension = Some(dimension);
        }
        if std::env::var_os("WGPU_MC_RELOAD_GRAPH").is_some() {
            self.pending_reload = true;
        }
        if let Ok(shift) = std::env::var("WGPU_MC_TIME_SHIFT")
            && let Ok(shift) = shift.parse::<f32>()
        {
            self.time_of_day = (self.time_of_day + shift * 1000.0).rem_euclid(24000.0);
            self.lightmap_dirty = true;
        }
        self.apply_pending_actions();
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
        // exercise the occlusion pass -> prepass cycle. `WGPU_MC_SHOT_HUD=1`
        // includes the egui overlay in the captured image.
        let with_hud = std::env::var_os("WGPU_MC_SHOT_HUD").is_some();
        self.draw(&view, false);
        self.draw(&view, false);
        self.draw(&view, with_hud);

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
                if r as u32 + g as u32 + b as u32 > 24 {
                    lit += 1;
                }
                ppm.extend_from_slice(&[r, g, b]);
            }
        }
        drop(data);
        readback.unmap();
        std::fs::write(path, &ppm).expect("write shot");
        eprintln!(
            "wrote {} ({lit} lit pixels of {})",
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
                        .with_title("wgpu-mc terrain playground")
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
        // Use the safe surface target (it owns an `Arc<Window>`), rather than
        // hand-built raw handles. This keeps the CAMetalLayer tied to the live
        // NSView for the whole surface lifetime.
        let surface: Arc<wgpu::Surface<'static>> = Arc::new(
            instance
                .create_surface(Arc::clone(&window))
                .expect("surface"),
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
            eprintln!(
                "warning: adapter lacks read-write storage textures; occlusion will be disabled"
            );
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
            .or_else(|| {
                caps.formats.iter().copied().find(|f| {
                    !matches!(
                        f,
                        wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                    )
                })
            })
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoNoVsync,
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
        let mut dimensions = Vec::new();
        for dimension in Dimension::ALL {
            let (world, spawn) =
                world::load_world(&self.save, dimension, self.radius).expect("world load");
            eprintln!(
                "{} spawn at {:?} yaw={} pitch={}",
                dimension.name(),
                spawn.pos,
                spawn.yaw,
                spawn.pitch
            );
            dimensions.push(LoadedDimension {
                dimension,
                world,
                spawn,
                keys: Vec::new(),
            });
        }

        // Register the union of every dimension's block palette once, then
        // resolve each dimension's local palette to engine block indices.
        let mut names = Vec::new();
        for loaded in &dimensions {
            for name in &loaded.world.palette {
                if !is_air_block(name) && !names.contains(name) {
                    names.push(name.clone());
                }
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
            names.iter().map(|name| name.as_str()).zip(paths.iter()),
        );
        for loaded in &mut dimensions {
            loaded.keys = loaded
                .world
                .palette
                .iter()
                .map(|name| {
                    if is_air_block(name) {
                        None
                    } else {
                        manager.block_index(name)
                    }
                })
                .collect();
        }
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
        scene.hiz_debug = false;

        let active_dimension = std::env::var("WGPU_MC_DIMENSION")
            .ok()
            .as_deref()
            .and_then(parse_dimension)
            .unwrap_or(Dimension::Overworld);
        let time_of_day = std::env::var("WGPU_MC_TIME")
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .unwrap_or(DEFAULT_TIME_OF_DAY)
            .rem_euclid(24000.0);
        let active = &dimensions[active_dimension.index()];
        let mesh_sections = mesh_dimension(&wm, &mut scene, active, self.radius);

        let manifest_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("res/wgpu_mc/graph_viewer.yaml");
        let manifest = std::fs::read_to_string(&manifest_path)
            .unwrap_or_else(|_| panic!("{} is missing", manifest_path.display()));
        let shader_pack: ShaderPackConfig =
            serde_yaml::from_str(&manifest).expect("graph_viewer.yaml");
        let resources = graph_resources(&wm.gpu, time_of_day, active_dimension);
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
            "pipelines: terrain_depth={} occlusion={}",
            graph.has_pipeline("terrain_depth"),
            graph.has_pipeline("occlusion")
        );
        let camera = Camera::from_spawn(&active.spawn);
        eprintln!(
            "spawn at {:?} yaw={} pitch={} (world: {})",
            camera.pos,
            camera.yaw.to_degrees(),
            camera.pitch.to_degrees(),
            self.save.display()
        );
        eprintln!(
            "controls: WASD move, arrows look, Space/Ctrl up/down, click terrain for mouse look, Esc releases"
        );

        let hud = Hud::new(&window, &wm.gpu.device, config.format);

        self.state = Some(AppState {
            wm,
            window: window.clone(),
            graph,
            scene,
            surface,
            config,
            camera,
            dimensions,
            active_dimension,
            mesh_sections,
            time_of_day,
            lightmap_time: time_of_day,
            lightmap_dirty: false,
            pending_dimension: None,
            pending_reload: false,
            status: "loaded bundled demo world".to_string(),
            hud,
            keys: HashSet::new(),
            focused: true,
            mouse_look: false,
            occluded: false,
            last_frame: Instant::now(),
            animation_time: std::env::var("WGPU_MC_ANIMATION_TIME")
                .ok()
                .and_then(|value| value.parse::<f32>().ok())
                .unwrap_or(0.0),
            last_frame_ms: 0.0,
            last_frame_report: Instant::now(),
            frame: 0,
            radius: self.radius,
        });

        if let Some(state) = &self.state {
            state.window.set_title(&state.caption());
            // Raise the viewer above an IDE/other game on launch. An occluded
            // Metal layer can otherwise block in `nextDrawable` forever.
            state.window.focus_window();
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
        let egui_response = state.hud.on_window_event(&state.window, &event);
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
                        // Toggle mouse-look so the HUD can be used while the
                        // cursor is released.
                        let enabled = !state.mouse_look;
                        state.set_mouse_look(enabled);
                    } else if !egui_response.consumed {
                        state.keys.insert(code);
                    }
                }
                ElementState::Released => {
                    state.keys.remove(&code);
                }
            },
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                // Clicking the terrain re-enters mouse-look; clicks on egui
                // widgets are consumed by egui and never reach this branch.
                if !egui_response.consumed && !state.mouse_look {
                    state.set_mouse_look(true);
                }
            }
            WindowEvent::Focused(focused) => {
                state.focused = focused;
                if !focused {
                    state.set_mouse_look(false);
                }
            }
            WindowEvent::Occluded(occluded) => {
                eprintln!("window occluded: {occluded}");
                state.occluded = occluded;
                if !occluded {
                    state.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // Raw mouse motion: independent of cursor position, window bounds and
        // the pointer-association grab, so it never stalls the way
        // CursorMoved does once the hidden CG cursor leaves the window.
        let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (self.state.as_mut(), event)
        else {
            return;
        };
        if !state.focused || !state.mouse_look {
            return;
        }
        const SENSITIVITY: f32 = 0.0025;
        state.camera.yaw += dx as f32 * SENSITIVITY;
        state.camera.pitch += dy as f32 * SENSITIVITY;
        state.camera.pitch = state.camera.pitch.clamp(-1.55, 1.55);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(state) = &mut self.state else {
            return;
        };
        // `nextDrawable` blocks indefinitely when the window is occluded
        // (fully covered/minimized), which was freezing the demo and could
        // starve other GPU apps. Wait for an `Occluded(false)` event instead.
        if state.occluded {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(8),
        ));
        state.render();
    }
}

fn main() {
    env_logger::init();
    let save = std::env::var_os("WGPU_MC_WORLD")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(DEMO_WORLD));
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
