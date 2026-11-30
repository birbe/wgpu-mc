//! GPU-driven terrain prototype: persistent section data, one-time GPU meshing,
//! per-frame GPU culling into indirect commands, and indirect rendering.
//!
//! Default demo: no CPU meshing and no per-frame readback. A small stats buffer
//! (visible/overflow counts + timestamps) is copied back roughly once per
//! second only for the HUD; it is never used to decide draws.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use egui::{Color32, RichText};
use glam::{Mat4, Vec3};
use shared_mesh::{MAX_INDICES, MAX_VERTICES, ModelTable, SectionInput};
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalPosition;
use winit::event::{
    ElementState, KeyEvent, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::cmp::{self, mesh_cpu};
use crate::gpu_batch::BatchMesher;
use crate::real_models::{AssetStore, build_real_model_table};
use crate::terrain::select_sections;
use crate::world::{
    LoadOptions, SectionSource, discover_region_dirs, load_world, shuffled_indices,
};

#[derive(Clone, Debug)]
pub struct Options {
    pub world: PathBuf,
    pub assets: Option<PathBuf>,
    pub sections: usize,
    pub grid: usize,
    pub layers: usize,
    pub y_min: i32,
    pub y_max: i32,
    pub center_chunk: Option<(i32, i32)>,
    pub slot_faces: usize,
    pub max_distance: f32,
    pub orbit_yaw: f32,
    pub orbit_pitch: f32,
    pub orbit_zoom: f32,
    pub player_camera: bool,
    pub smoke: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FlyInput {
    pub forward: f32,
    pub strafe: f32,
    pub up: f32,
}

/// Free-fly camera in the same scene-normalised space as the orbit camera.
#[derive(Clone, Copy, Debug)]
pub struct FlyCamera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
    pub velocity: Vec3,
}

impl FlyCamera {
    pub const MIN_SPEED: f32 = 0.1;
    pub const MAX_SPEED: f32 = 200.0;
    pub const DEFAULT_SPEED: f32 = 12.0;
    pub const LOOK_SENSITIVITY: f32 = 0.0025;

    pub fn from_view(eye: Vec3, target: Vec3, speed: f32) -> Self {
        let forward = (target - eye).normalize_or_zero();
        let forward = if forward.length_squared() > 0.0 {
            forward
        } else {
            Vec3::NEG_Z
        };
        let yaw = forward.x.atan2(forward.z);
        let pitch = forward.y.clamp(-1.0, 1.0).asin();
        Self {
            position: eye,
            yaw,
            pitch,
            speed: speed.clamp(Self::MIN_SPEED, Self::MAX_SPEED),
            velocity: Vec3::ZERO,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(
            self.yaw.sin() * cp,
            self.pitch.sin(),
            self.yaw.cos() * cp,
        )
    }

    pub fn right(&self) -> Vec3 {
        let right = Vec3::Y.cross(self.forward());
        right.normalize_or_zero()
    }

    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * Self::LOOK_SENSITIVITY;
        self.pitch = (self.pitch - dy * Self::LOOK_SENSITIVITY)
            .clamp(-89f32.to_radians(), 89f32.to_radians());
    }

    /// Multiplicative wheel step: one notch up/down is 20% faster/slower.
    pub fn scroll_speed(&mut self, notches: f32) {
        self.speed = (self.speed * 1.2f32.powf(notches))
            .clamp(Self::MIN_SPEED, Self::MAX_SPEED);
    }

    /// Frame-rate-independent movement with exponential acceleration/damping.
    pub fn step(&mut self, dt: f32, input: FlyInput) {
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        let mut wish = self.forward() * input.forward.clamp(-1.0, 1.0)
            + self.right() * input.strafe.clamp(-1.0, 1.0)
            + Vec3::Y * input.up.clamp(-1.0, 1.0);
        if wish.length_squared() > 0.0 {
            wish = wish.normalize();
        }
        let target = wish * self.speed;
        let accel = if wish.length_squared() > 0.0 { 10.0 } else { 8.0 };
        self.velocity += (target - self.velocity) * (1.0 - (-accel * dt).exp());
        self.position += self.velocity * dt;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IdentityRecord {
    pub gi: u32,
    pub grid: [i32; 3],
    pub palette_len: u32,
    pub checksum: u32,
    pub origin: [f32; 3],
    /// State ids at local x=8,z=8, y=0..15.
    pub samples: [u32; 16],
}

#[derive(Clone, Copy, Debug)]
pub struct GpuStats {
    pub drawn: u32,
    pub overflow: u32,
    pub empty: u32,
    pub frame_ms: f32,
    pub render_valid: bool,
    pub readback_age: u32,
    pub valid: bool,
}

impl Default for GpuStats {
    fn default() -> Self {
        Self {
            drawn: 0,
            overflow: 0,
            empty: 0,
            frame_ms: 0.0,
            render_valid: false,
            readback_age: 0,
            valid: false,
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    center: [f32; 4],
    camera: [f32; 4],
    // scale, max_distance, section_count, 0
    params: [f32; 4],
    // index_capacity, vertex_slot_words, index_slot_words, 0
    slots: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SectionMeta {
    origin: [f32; 4],
    center_radius: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

const CULL_SHADER: &str = r#"
struct Scene {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,
    camera: vec4<f32>,
    params: vec4<f32>,   // scale, max_distance, section_count, -
    slots: vec4<u32>,    // index_capacity, vertex_slot_words, index_slot_words, -
};
struct Meta {
    origin: vec4<f32>,
    center_radius: vec4<f32>,
};
struct Draw {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> section_data: array<Meta>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read_write> draws: array<Draw>;
@group(0) @binding(4) var<storage, read_write> visible: array<u32>;
@group(0) @binding(5) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> offsets: array<u32>;

@compute @workgroup_size(64)
fn cull_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let count = u32(scene.params.z);
    if (i >= count) { return; }

    // Keep draw slot == section id (== meta id) for every section. Culled
    // sections get a zero draw instead of leaving stale compacted commands.
    draws[i] = Draw(0u, 0u, 0u, 0, 0u);

    let base = i * 4u;
    let overflow = counters[base + 3u];
    if (overflow != 0u) {
        atomicAdd(&stats[1], 1u);
        return;
    }
    let vbase = offsets[i * 2u];
    let ibase = offsets[i * 2u + 1u];
    let section_count = u32(scene.params.z);
    var vend = scene.slots.y;
    var iend = scene.slots.z;
    if (i + 1u < section_count) {
        vend = offsets[(i + 1u) * 2u];
        iend = offsets[(i + 1u) * 2u + 1u];
    }
    let vertex_count = vend - vbase;
    let index_count = iend - ibase;
    if (vertex_count == 0u) {
        atomicAdd(&stats[2], 1u);
        return;
    }

    let c = section_data[i].center_radius.xyz;
    let r = section_data[i].center_radius.w;
    if (distance(scene.camera.xyz, c) > scene.params.y + r) { return; }

    // Frustum planes from the view-projection matrix (wgpu depth 0..1).
    let vp = scene.view_proj;
    let row0 = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let row1 = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let row2 = vec4<f32>(vp[0].z, vp[1].z, vp[2].z, vp[3].z);
    let row3 = vec4<f32>(vp[0].w, vp[1].w, vp[2].w, vp[3].w);
    let planes = array<vec4<f32>, 6>(
        row3 + row0, // left
        row3 - row0, // right
        row3 + row1, // bottom
        row3 - row1, // top
        row2,        // near
        row3 - row2, // far
    );
    for (var p = 0u; p < 6u; p++) {
        if (dot(planes[p].xyz, c) + planes[p].w < -r) { return; }
    }

    let slot = atomicAdd(&stats[0], 1u);
    visible[slot] = i;
    // Compact arena indices are absolute vertex indices; fixed-slot meshes
    // store slot-local indices and need base_vertex = range base.
    let base_vertex = select(i32(vbase), 0, scene.slots.w != 0u);
    draws[i] = Draw(index_count, 1u, ibase, base_vertex, i);
}
"#;

const RENDER_SHADER: &str = r#"
struct Scene {
    view_proj: mat4x4<f32>,
    center: vec4<f32>,
    camera: vec4<f32>,
    params: vec4<f32>,
    slots: vec4<u32>,
};
struct Meta {
    origin: vec4<f32>,
    center_radius: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> section_data: array<Meta>;
@group(0) @binding(2) var terrain_texture: texture_2d_array<f32>;
@group(0) @binding(3) var terrain_sampler: sampler;

struct VsIn {
    @location(0) pos_flags: vec4<u32>,
    @location(1) uv: vec2<u32>,
    @location(2) sprite_light: vec2<u32>,
    @location(3) color: vec4<u32>,
};
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    @location(2) tint: vec3<f32>,
    @location(3) shade: f32,
};

fn layer_color(layer: u32) -> vec3<f32> {
    switch layer {
        case 0u: { return vec3<f32>(0.55, 0.55, 0.60); }
        case 1u: { return vec3<f32>(0.45, 0.30, 0.18); }
        case 2u: { return vec3<f32>(0.30, 0.50, 0.22); }
        case 3u: { return vec3<f32>(0.36, 0.68, 0.26); }
        case 4u: { return vec3<f32>(0.42, 0.28, 0.14); }
        case 5u: { return vec3<f32>(0.18, 0.45, 0.18); }
        case 6u: { return vec3<f32>(0.78, 0.70, 0.48); }
        default: { return vec3<f32>(0.26, 0.46, 0.72); }
    }
}

fn normal_shade(code: u32) -> f32 {
    switch code {
        case 1u: { return 0.72; }
        case 2u: { return 0.88; }
        case 3u: { return 1.00; }
        case 4u: { return 0.55; }
        case 5u: { return 0.80; }
        case 6u: { return 0.66; }
        default: { return 0.90; }
    }
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) section_id: u32) -> VsOut {
    let flags = in.pos_flags.w & 7u;
    var p = vec3<u32>(in.pos_flags.x, in.pos_flags.y, in.pos_flags.z);
    if ((flags & 1u) != 0u) { p.x = p.x + 256u; }
    if ((flags & 2u) != 0u) { p.y = p.y + 256u; }
    if ((flags & 4u) != 0u) { p.z = p.z + 256u; }

    let layer = in.sprite_light.x;
    let light = in.sprite_light.y & 0xffu;
    let ao = (in.sprite_light.y >> 8u) & 0xffu;
    let normal_code = in.pos_flags.w >> 3u;

    let origin = section_data[section_id].origin.xyz;
    let world = origin + vec3<f32>(f32(p.x), f32(p.y), f32(p.z)) / 16.0;
    let pos = (world - scene.center.xyz) * scene.params.x;

    let tint_srgb = vec3<f32>(f32(in.color.x), f32(in.color.y), f32(in.color.z)) / 255.0;
    // Biome tint is authored in sRGB; the texture sample is linear. Convert
    // before multiplying so grass is not an over-bright lime green.
    let tint = select(
        pow((tint_srgb + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)),
        tint_srgb / 12.92,
        tint_srgb <= vec3<f32>(0.04045),
    );
    let sky = f32(light >> 4u) / 15.0;
    let block = f32(light & 15u) / 15.0;
    let light_factor = 0.35 + 0.65 * max(sky, block);
    let ao_factor = 0.45 + 0.55 * (min(f32(ao), 3.0) / 3.0);
    let brightness = clamp(light_factor * ao_factor * normal_shade(normal_code), 0.02, 1.0);

    var out: VsOut;
    out.position = scene.view_proj * vec4<f32>(pos, 1.0);
    let layer_size = max(scene.params.w, 1.0);
    out.uv = vec2<f32>(f32(in.uv.x), f32(in.uv.y)) / layer_size;
    out.layer = layer;
    out.tint = tint;
    out.shade = brightness;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSampleLevel(
        terrain_texture,
        terrain_sampler,
        in.uv,
        i32(in.layer),
        0.0,
    );
    if (tex.a < 0.5) { discard; }
    return vec4<f32>(tex.rgb * in.tint * in.shade, 1.0);
}
"#;

// Debug-only readback of what the GPU actually fetched from the resident
// section grid. The section buffer is viewed as raw u32 words so this checks
// the host SectionInput ABI rather than reusing the Rust struct layout.
const IDENTITY_SHADER: &str = r#"
struct Meta {
    origin: vec4<f32>,
    center_radius: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> sections: array<u32>;
@group(0) @binding(1) var<storage, read> mesh_indices: array<u32>;
@group(0) @binding(2) var<storage, read> metas: array<Meta>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;

const SECTION_WORDS: u32 = 8452u;   // sizeof(SectionInput) / 4
const INDICES_WORD: u32 = 256u;
const PALETTE_LEN_WORD: u32 = 8448u;
const RECORD_WORDS: u32 = 24u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mi = gid.x;
    if (mi >= params[0]) { return; }
    let gi = mesh_indices[mi];
    let dims = vec3<i32>(i32(params[5]), i32(params[6]), i32(params[7]));
    let origin = vec3<i32>(i32(params[8]), i32(params[9]), i32(params[10]));
    let x = i32(gi % u32(dims.x));
    let z = i32((gi / u32(dims.x)) % u32(dims.z));
    let y = i32(gi / (u32(dims.x) * u32(dims.z)));
    let base = gi * SECTION_WORDS;
    let plen = sections[base + PALETTE_LEN_WORD];
    var sum = 0u;
    for (var i = 0u; i < 4096u; i = i + 1u) {
        let idx = sections[base + INDICES_WORD + i];
        let state = select(0u, sections[base + idx], idx < plen);
        sum = sum * 31u + state;
    }
    let o = mi * RECORD_WORDS;
    out[o] = bitcast<u32>(origin.x + x);
    out[o + 1u] = bitcast<u32>(origin.y + y);
    out[o + 2u] = bitcast<u32>(origin.z + z);
    out[o + 3u] = plen;
    out[o + 4u] = sum;
    out[o + 5u] = bitcast<u32>(metas[mi].origin.x);
    out[o + 6u] = bitcast<u32>(metas[mi].origin.y);
    out[o + 7u] = bitcast<u32>(metas[mi].origin.z);
    for (var ly = 0u; ly < 16u; ly = ly + 1u) {
        let idx = sections[base + INDICES_WORD + ly * 256u + 8u * 16u + 8u];
        out[o + 8u + ly] = select(0u, sections[base + idx], idx < plen);
    }
}
"#;

#[allow(dead_code)]
pub struct GpuDrivenTerrain {
    pub scene: SceneData,
    pub slot_faces: usize,
    pub mesh_ms: f64,
    pub stats: GpuStats,
    pub mesh_memory_bytes: u64,
    pub texture_memory_bytes: u64,
    pub texture_size: u32,
    pub total_vertices: u32,
    pub total_indices: u32,
    pub mesh_faces: u64,
    pub mesh_vertices: u64,
    pub mesh_nonempty: usize,
    pub mesh_overflow: usize,
    pub draw_mode: &'static str,

    section_buf: wgpu::Buffer,
    table_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    mesh_indices_buf: Option<wgpu::Buffer>,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    visible_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    scene_buf: wgpu::Buffer,

    mesh_pipeline: wgpu::ComputePipeline,
    mesh_bind: wgpu::BindGroup,
    count_pipeline: wgpu::ComputePipeline,
    count_bind: wgpu::BindGroup,
    compact_pipeline: wgpu::ComputePipeline,
    compact_layout: wgpu::BindGroupLayout,
    offsets_buf: wgpu::Buffer,
    cull_pipeline: wgpu::ComputePipeline,
    cull_bind: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    render_bind: wgpu::BindGroup,

    texture: wgpu::Texture,
    texture_sampler: wgpu::Sampler,
    query_set: Option<wgpu::QuerySet>,
    timestamp_resolve: Option<wgpu::Buffer>,
    timestamp_staging: Option<wgpu::Buffer>,
    timestamp_period_ns: f32,

    vertex_slot_words: u32,
    index_slot_words: u32,
    section_count: usize,
    section_buffer_count: usize,
    grid_mode: bool,
    frame_index: u64,
    caps: Caps,
}

#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub backend: wgpu::Backend,
    pub adapter: [u8; 64],
    pub multi_draw_indirect_count: bool,
    pub indirect_first_instance: bool,
    pub timestamp_query: bool,
    pub immediates: bool,
    pub indirect_execution: bool,
    pub max_storage_buffers: u32,
    pub max_storage_binding: u64,
    pub max_buffer_size: u64,
    pub multi_draw: bool,
}

impl GpuDrivenTerrain {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut scene: SceneData,
        slot_faces: usize,
        max_distance: f32,
        caps: Caps,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let section_count = scene.sections.len();
        if section_count == 0 {
            return Err("GPU-driven scene has no sections".into());
        }
        let grid_mode = !scene.grid_sections.is_empty();
        let section_buffer_count = if grid_mode {
            scene.grid_sections.len()
        } else {
            scene.sections.len()
        };
        let mesh_count = if grid_mode {
            scene.mesh_indices.len()
        } else {
            scene.sections.len()
        };
        let grid_dims = scene.grid_dims;
        let grid_origin = scene.grid_origin;
        let mut slot_faces = slot_faces.max(1);
        let limits = device.limits();
        let max_by_vertex = (limits.max_storage_buffer_binding_size / (mesh_count as u64 * 64))
            .min(limits.max_buffer_size / (mesh_count as u64 * 64));
        let max_by_index = (limits.max_storage_buffer_binding_size / (mesh_count as u64 * 24))
            .min(limits.max_buffer_size / (mesh_count as u64 * 24));
        let max_slot = max_by_vertex.min(max_by_index) as usize;
        if max_slot == 0 {
            return Err(format!(
                "{mesh_count} sections cannot fit any slot at max binding {:.1} MiB",
                limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0)
            ));
        }
        if slot_faces > max_slot {
            println!(
                "slot capacity reduced {slot_faces} -> {max_slot} faces/section to fit {mesh_count} sections in {:.1} MiB bindings",
                limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0)
            );
            slot_faces = max_slot;
        }
        let vertices_per_slot = (slot_faces * 4) as u32;
        let vertex_slot_words = vertices_per_slot * 4; // 4 u32 words per 16-byte vertex
        let index_slot_words = (slot_faces * 6) as u32;
        let index_capacity = index_slot_words;
        let vertex_capacity = vertices_per_slot;

        if !caps.indirect_first_instance {
            return Err("INDIRECT_FIRST_INSTANCE is required for per-section origins".into());
        }
        let mesh_wgsl = spirv_to_wgsl(include_bytes!(env!("mesher_gpu.spv")))?;
        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("persistent mesh module"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(mesh_wgsl)),
        });
        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull module"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(CULL_SHADER)),
        });
        let render_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render module"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(RENDER_SHADER)),
        });

        let mut mesh_entries = vec![
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, false),
            storage_entry(5, true),
        ];
        if grid_mode {
            mesh_entries.push(storage_entry(6, true));
        }
        let (texture, texture_view, texture_sampler, texture_memory_bytes) =
            create_texture_array(device, queue, &scene.sprite_textures, scene.texture_size)?;
        let texture_size = scene.texture_size;
        let mesh_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh layout"),
            entries: &mesh_entries,
        });
        let count_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("count layout"),
            entries: &[
                storage_entry_compute(0, true),
                storage_entry_compute(1, true),
                storage_entry_compute(2, false),
                storage_entry_compute(3, true),
                storage_entry_compute(4, true),
            ],
        });
        let compact_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compact mesh layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, true),
                storage_entry(6, true),
            ],
        });
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cull layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry_compute(1, true),
                storage_entry_compute(2, true),
                storage_entry_compute(3, false),
                storage_entry_compute(4, false),
                storage_entry_compute(5, false),
                storage_entry_compute(6, true),
            ],
        });
        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry_vertex(1, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh pl"),
            bind_group_layouts: &[Some(&mesh_layout)],
            immediate_size: 0,
        });
        let mesh_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("persistent mesh pipeline"),
            layout: Some(&mesh_pl),
            module: &mesh_module,
            entry_point: Some(if grid_mode {
                "main_batch_grid"
            } else {
                "main_batch"
            }),
            compilation_options: Default::default(),
            cache: None,
        });
        let count_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("count pl"),
            bind_group_layouts: &[Some(&count_layout)],
            immediate_size: 0,
        });
        let count_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("count pipeline"),
            layout: Some(&count_pl),
            module: &mesh_module,
            entry_point: Some("main_batch_grid_count"),
            compilation_options: Default::default(),
            cache: None,
        });
        let compact_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compact pl"),
            bind_group_layouts: &[Some(&compact_layout)],
            immediate_size: 0,
        });
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compact mesh pipeline"),
            layout: Some(&compact_pl),
            module: &mesh_module,
            entry_point: Some("main_batch_grid_compact"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull pl"),
            bind_group_layouts: &[Some(&cull_layout)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull pipeline"),
            layout: Some(&cull_pl),
            module: &cull_module,
            entry_point: Some("cull_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render pl"),
            bind_group_layouts: &[Some(&render_layout)],
            immediate_size: 0,
        });
        let attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint8x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint16x2,
                offset: 4,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint16x2,
                offset: 8,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint8x4,
                offset: 12,
                shader_location: 3,
            },
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: 16,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        };
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("indirect terrain pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let section_size = std::mem::size_of::<SectionInput>() as u64;
        let section_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident sections"),
            size: section_size * section_buffer_count as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident model table"),
            size: ModelTable::gpu_bytes_len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut params = [0u32; 16];
        params[0] = mesh_count as u32;
        params[1] = vertex_capacity;
        params[2] = index_capacity;
        params[3] = vertex_slot_words;
        params[4] = index_slot_words;
        params[5] = grid_dims[0];
        params[6] = grid_dims[1];
        params[7] = grid_dims[2];
        params[8] = grid_origin[0] as u32;
        params[9] = grid_origin[1] as u32;
        params[10] = grid_origin[2] as u32;
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let mesh_indices_buf = if grid_mode {
            let bytes: Vec<u8> = scene
                .mesh_indices
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh section indices"),
                    contents: &bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                }),
            )
        } else {
            None
        };
        let offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("section mesh offsets"),
            size: (mesh_count * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh counters"),
            size: (section_count * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh vertex slots"),
            size: (section_count * vertex_slot_words as usize * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh index slots"),
            size: (section_count * index_slot_words as usize * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut meta = Vec::with_capacity(section_count);
        for s in &scene.sections {
            let ox = s.chunk_x as f32 * 16.0;
            let oy = s.section_y as f32 * 16.0;
            let oz = s.chunk_z as f32 * 16.0;
            let cx = (ox + 8.0 - scene.center[0]) * scene.scale;
            let cy = (oy + 8.0 - scene.center[1]) * scene.scale;
            let cz = (oz + 8.0 - scene.center[2]) * scene.scale;
            let radius = 3f32.sqrt() * 8.0 * scene.scale;
            meta.push(SectionMeta {
                origin: [ox, oy, oz, 0.0],
                center_radius: [cx, cy, cz, radius],
            });
        }
        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("section meta"),
            contents: bytemuck::cast_slice(&meta),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indirect commands"),
            size: (section_count * std::mem::size_of::<DrawArgs>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visible section list"),
            size: (section_count * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu stats"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu stats staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene uniform"),
            size: std::mem::size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (query_set, timestamp_resolve, timestamp_staging, timestamp_period_ns) =
            if caps.timestamp_query {
                let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu-driven timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 4,
                });
                let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp resolve"),
                    size: 32,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp staging"),
                    size: 32,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (
                    Some(qs),
                    Some(resolve),
                    Some(staging),
                    queue.get_timestamp_period(),
                )
            } else {
                (None, None, None, 0.0)
            };

        let mesh_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh bind"),
            layout: &mesh_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buf.as_entire_binding(),
                },
            ]
            .into_iter()
            .chain(mesh_indices_buf.as_ref().map(|b| wgpu::BindGroupEntry {
                binding: 6,
                resource: b.as_entire_binding(),
            }))
            .collect::<Vec<_>>(),
        });
        let count_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("count bind"),
            layout: &count_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: mesh_indices_buf
                        .as_ref()
                        .map(|b| b.as_entire_binding())
                        .unwrap_or_else(|| offsets_buf.as_entire_binding()),
                },
            ],
        });
        let cull_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull bind"),
            layout: &cull_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: visible_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: offsets_buf.as_entire_binding(),
                },
            ],
        });
        let render_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render bind"),
            layout: &render_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&texture_sampler),
                },
            ],
        });

        if grid_mode {
            queue.write_buffer(&section_buf, 0, unsafe {
                std::slice::from_raw_parts(
                    scene.grid_sections.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(scene.grid_sections.as_slice()),
                )
            });
        } else {
            let inputs: Vec<SectionInput> = scene
                .sections
                .iter()
                .map(|s| {
                    let mut input = s.to_input();
                    input.section_id = 0;
                    input
                })
                .collect();
            queue.write_buffer(&section_buf, 0, unsafe {
                std::slice::from_raw_parts(
                    inputs.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(inputs.as_slice()),
                )
            });
        }
        let table_bytes = scene.table.gpu_bytes();
        queue.write_buffer(&table_buf, 0, &table_bytes);
        scene.grid_sections = Vec::new();
        scene.sprite_textures = Vec::new();
        let terrain = Self {
            scene,
            slot_faces,
            mesh_ms: 0.0,
            stats: GpuStats::default(),
            total_vertices: (section_count * vertices_per_slot as usize) as u32,
            total_indices: (section_count * index_slot_words as usize) as u32,
            texture_memory_bytes,
            texture_size,
            texture,
            texture_sampler,
            mesh_faces: 0,
            mesh_vertices: 0,
            mesh_nonempty: 0,
            mesh_overflow: 0,
            mesh_memory_bytes: (section_count * vertex_slot_words as usize * 4
                + section_count * index_slot_words as usize * 4
                + section_buffer_count * section_size as usize
                + section_count * std::mem::size_of::<SectionMeta>()
                + section_count * std::mem::size_of::<DrawArgs>()
                + section_count * 4
                + section_count * 4
                + 16
                + ModelTable::gpu_bytes_len()) as u64,
            draw_mode: if grid_mode {
                "compact arena: count + prefix + emit (1 multi-draw)"
            } else if caps.multi_draw {
                "1 multi-draw indirect (fixed max command count)"
            } else {
                "one indirect draw per section slot"
            },
            section_buf,
            table_buf,
            params_buf,
            counter_buf,
            mesh_indices_buf,
            vertex_buf,
            index_buf,
            meta_buf,
            indirect_buf,
            visible_buf,
            stats_buf,
            stats_staging,
            scene_buf,
            mesh_pipeline,
            mesh_bind,
            count_pipeline,
            count_bind,
            compact_pipeline,
            compact_layout,
            offsets_buf,
            cull_pipeline,
            cull_bind,
            render_pipeline,
            render_bind,
            query_set,
            timestamp_resolve,
            timestamp_staging,
            timestamp_period_ns,
            vertex_slot_words,
            index_slot_words,
            section_count: mesh_count,
            section_buffer_count,
            grid_mode,
            frame_index: 0,
            caps,
        };
        terrain.write_scene(
            queue,
            Mat4::IDENTITY,
            Vec3::new(7.0, 4.0, 7.0),
            max_distance,
        );
        Ok(terrain)
    }

    fn mesh_all_grid(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        let total_start = Instant::now();
        let mesh_count = self.section_count;
        let mut params = [0u32; 16];
        params[0] = mesh_count as u32;
        params[5] = self.scene.grid_dims[0];
        params[6] = self.scene.grid_dims[1];
        params[7] = self.scene.grid_dims[2];
        params[8] = self.scene.grid_origin[0] as u32;
        params[9] = self.scene.grid_origin[1] as u32;
        params[10] = self.scene.grid_origin[2] as u32;
        // Pass 1: count faces per meshed section. Each chunk is submitted
        // separately because params[11] must be captured with that dispatch.
        let mut clear_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compact count clear"),
        });
        clear_enc.clear_buffer(&self.counter_buf, 0, Some((mesh_count * 16) as u64));
        queue.submit(Some(clear_enc.finish()));
        let per_dispatch = ((65535u64 * 64) / shared_mesh::BLOCK_COUNT as u64).max(1) as usize;
        let mut start = 0usize;
        while start < mesh_count {
            let count = (mesh_count - start).min(per_dispatch);
            let mut cparams = params;
            cparams[11] = start as u32;
            queue.write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&cparams));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("compact count chunk"),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact count pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.count_pipeline);
            pass.set_bind_group(0, &self.count_bind, &[]);
            pass.dispatch_workgroups(
                ((count * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
            drop(pass);
            queue.submit(Some(enc.finish()));
            start += count;
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let count_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact count staging"),
            size: (mesh_count * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut read_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compact count readback"),
        });
        read_enc.copy_buffer_to_buffer(
            &self.counter_buf,
            0,
            &count_staging,
            0,
            (mesh_count * 16) as u64,
        );
        queue.submit(Some(read_enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let counts = read_buffer(device, &count_staging, mesh_count * 16);
        let mut faces = vec![0u32; mesh_count];
        let mut total_faces = 0u64;
        for i in 0..mesh_count {
            faces[i] = u32::from_le_bytes(counts[i * 16 + 8..i * 16 + 12].try_into().unwrap());
            total_faces += faces[i] as u64;
        }
        let mut nz: Vec<u32> = faces.iter().copied().filter(|&f| f > 0).collect();
        nz.sort_unstable();
        let min_f = nz.first().copied().unwrap_or(0);
        let med_f = nz.get(nz.len() / 2).copied().unwrap_or(0);
        let p95_f = nz
            .get((nz.len() * 95 / 100).min(nz.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0);
        let max_f = nz.last().copied().unwrap_or(0);
        let max_i = faces
            .iter()
            .enumerate()
            .max_by_key(|&(_, f)| *f)
            .map(|(i, _)| i)
            .unwrap_or(0);
        if let Some(src) = self.scene.sections.get(max_i) {
            println!(
                "count max section: mesh_i={max_i} origin=({}, {}, {}) solid_blocks={} palette_len={} faces={}",
                src.chunk_x,
                src.chunk_z,
                src.section_y,
                src.solid_blocks,
                src.palette.len(),
                max_f
            );
        }
        println!(
            "count breakdown: processed={mesh_count}, nonempty={}, skipped_enclosed={}, min={min_f}, median={med_f}, p95={p95_f}, max={max_f}, total_faces={total_faces}",
            nz.len(),
            self.scene.skipped_enclosed
        );
        let total_vertices = total_faces * 4;
        let total_indices = total_faces * 6;
        if total_indices != total_faces * 6 {
            return Err("index total mismatch".into());
        }

        let mut offsets = vec![0u8; mesh_count * 8];
        let mut counters = vec![0u8; mesh_count * 16];
        let mut ranges = Vec::with_capacity(mesh_count);
        let mut vertex_base = 0u32;
        let mut index_base = 0u32;
        for i in 0..mesh_count {
            let v = vertex_base;
            let ix = index_base;
            offsets[i * 8..i * 8 + 4].copy_from_slice(&v.to_le_bytes());
            offsets[i * 8 + 4..i * 8 + 8].copy_from_slice(&ix.to_le_bytes());
            counters[i * 16..i * 16 + 4].copy_from_slice(&v.to_le_bytes());
            counters[i * 16 + 4..i * 16 + 8].copy_from_slice(&ix.to_le_bytes());
            ranges.push([v, ix]);
            vertex_base += faces[i] * 4;
            index_base += faces[i] * 6;
        }
        if std::env::var("MC_IDENTITY").ok().as_deref() == Some("1") {
            let dims = self.scene.grid_dims;
            let origin = self.scene.grid_origin;
            let mut samples = vec![0usize, 1, 2];
            if mesh_count > 4 {
                samples.push(mesh_count / 2);
            }
            samples.push(mesh_count.saturating_sub(1));
            samples.sort_unstable();
            samples.dedup();
            for &mi in samples.iter().filter(|&&mi| mi < mesh_count) {
                let gi = self.scene.mesh_indices[mi];
                let ix = (gi % dims[0]) as i32;
                let iz = ((gi / dims[0]) % dims[2]) as i32;
                let iy = (gi / (dims[0] * dims[2])) as i32;
                let src = &self.scene.sections[mi];
                println!(
                    "id-chain mi={mi} gi={gi} grid=({},{},{}) source=({},{},{}) range=({},{}) meta_origin=({},{},{}) draw_index={mi} first_instance={mi}",
                    origin[0] + ix,
                    origin[1] + iy,
                    origin[2] + iz,
                    src.chunk_x,
                    src.section_y,
                    src.chunk_z,
                    ranges[mi][0],
                    ranges[mi][1],
                    src.chunk_x * 16,
                    src.section_y as i32 * 16,
                    src.chunk_z * 16
                );
            }
        }
        queue.write_buffer(&self.offsets_buf, 0, &offsets);
        queue.write_buffer(&self.counter_buf, 0, &counters);

        params[1] = total_vertices as u32;
        params[2] = total_indices as u32;
        queue.write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&params));

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact vertices"),
            size: total_vertices * 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compact indices"),
            size: total_indices * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mesh_indices = self
            .mesh_indices_buf
            .as_ref()
            .ok_or("missing mesh indices")?;
        let mesh_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compact mesh bind"),
            layout: &self.compact_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mesh_indices.as_entire_binding(),
                },
            ],
        });
        self.vertex_buf = vertex_buf;
        self.index_buf = index_buf;
        self.mesh_bind = mesh_bind;

        // Pass 2: emit into the compact ranges, one submission per chunk.
        let mut start = 0usize;
        while start < mesh_count {
            let count = (mesh_count - start).min(per_dispatch);
            let mut cparams = params;
            cparams[11] = start as u32;
            queue.write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&cparams));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("compact emit chunk"),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact emit pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compact_pipeline);
            pass.set_bind_group(0, &self.mesh_bind, &[]);
            pass.dispatch_workgroups(
                ((count * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
            drop(pass);
            queue.submit(Some(enc.finish()));
            start += count;
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        self.mesh_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        self.total_vertices = total_vertices as u32;
        self.total_indices = total_indices as u32;
        self.mesh_faces = total_faces;
        self.mesh_vertices = total_vertices;
        self.mesh_nonempty = faces.iter().filter(|&&f| f > 0).count();
        self.mesh_overflow = 0;
        self.mesh_memory_bytes = (self.section_buffer_count * std::mem::size_of::<SectionInput>()
            + total_vertices as usize * 16
            + total_indices as usize * 4
            + mesh_count * std::mem::size_of::<SectionMeta>()
            + mesh_count * std::mem::size_of::<DrawArgs>()
            + mesh_count * 4
            + mesh_count * 8
            + 16
            + ModelTable::gpu_bytes_len()) as u64;
        println!(
            "compact mesh: {} faces, {} vertices, {} indices, {:.1} MiB, {} non-empty sections",
            total_faces,
            total_vertices,
            total_indices,
            self.mesh_memory_bytes as f64 / (1024.0 * 1024.0),
            self.mesh_nonempty
        );
        Ok(())
    }

    /// One-time GPU meshing. Only called for initial load or changed sections.
    pub fn mesh_all(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        if self.grid_mode {
            return self.mesh_all_grid(device, queue);
        }
        // Fixed-slot fallback for the sampled/isolated mode.
        let mut offsets = vec![0u8; self.section_count * 8];
        for i in 0..self.section_count {
            offsets[i * 8..i * 8 + 4]
                .copy_from_slice(&(i as u32 * self.vertex_slot_words / 4).to_le_bytes());
            offsets[i * 8 + 4..i * 8 + 8]
                .copy_from_slice(&(i as u32 * self.index_slot_words).to_le_bytes());
        }
        queue.write_buffer(&self.offsets_buf, 0, &offsets);
        let mesh_start = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("persistent mesh dispatch"),
        });
        encoder.clear_buffer(&self.counter_buf, 0, Some((self.section_count * 16) as u64));
        let sections_per_dispatch =
            ((65535u64 * 64) / shared_mesh::BLOCK_COUNT as u64).max(1) as usize;
        let mut sect_start = 0usize;
        while sect_start < self.section_count {
            let count = (self.section_count - sect_start).min(sections_per_dispatch);
            let cparams = [
                self.section_count as u32,
                MAX_VERTICES as u32,
                MAX_INDICES as u32,
                self.vertex_slot_words,
                self.index_slot_words,
                0,
                0,
                0,
                0,
                0,
                0,
                sect_start as u32,
                0,
                0,
                0,
                0,
            ];
            queue.write_buffer(&self.params_buf, 0, bytemuck::cast_slice(&cparams));
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("persistent mesh pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.mesh_pipeline);
                pass.set_bind_group(0, &self.mesh_bind, &[]);
                pass.dispatch_workgroups(
                    ((count * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                    1,
                    1,
                );
            }
            sect_start += count;
        }
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        self.mesh_ms = mesh_start.elapsed().as_secs_f64() * 1000.0;

        // One-time diagnostic readback of the per-section counters. This is
        // not used for rendering or cull decisions; it reports actual output.
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh counter stats staging"),
            size: (self.section_count * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mesh stats readback"),
        });
        enc.copy_buffer_to_buffer(
            &self.counter_buf,
            0,
            &staging,
            0,
            (self.section_count * 16) as u64,
        );
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            if let Ok(data) = slice.get_mapped_range() {
                let mut nonzero = 0usize;
                let mut total_faces = 0u64;
                let mut total_vertices = 0u64;
                let mut total_indices = 0u64;
                let mut overflow = 0usize;
                for i in 0..self.section_count {
                    let base = i * 16;
                    let vc = u32::from_le_bytes(data[base..base + 4].try_into().unwrap()) as u64;
                    let ic =
                        u32::from_le_bytes(data[base + 4..base + 8].try_into().unwrap()) as u64;
                    let fc =
                        u32::from_le_bytes(data[base + 8..base + 12].try_into().unwrap()) as u64;
                    let of = u32::from_le_bytes(data[base + 12..base + 16].try_into().unwrap());
                    if fc > 0 {
                        nonzero += 1;
                    }
                    if of != 0 {
                        overflow += 1;
                    }
                    total_faces += fc;
                    total_vertices += vc;
                    total_indices += ic;
                }
                self.mesh_faces = total_faces;
                self.mesh_vertices = total_vertices;
                self.mesh_nonempty = nonzero;
                self.mesh_overflow = overflow;
                println!(
                    "GPU mesh stats: {nonzero} non-empty / {} sections, {total_faces} faces, {total_vertices} vertices, {total_indices} indices, {overflow} overflow",
                    self.section_count
                );
                drop(data);
            }
            staging.unmap();
        }
        Ok(())
    }

    /// GPU-side identity/readback check. For every mesh index the debug kernel
    /// recomputes the grid coordinates from `mesh_indices[mi]`, checksums the
    /// SectionInput it actually read from the resident grid, and reads the
    /// SectionMeta origin used by the draw. Every record is compared with the
    /// CPU source section before returning.
    pub fn debug_identity(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<IdentityRecord>, String> {
        let Some(mesh_indices_buf) = &self.mesh_indices_buf else {
            return Err("debug_identity requires grid mode".into());
        };
        if !self.grid_mode {
            return Err("debug_identity requires grid mode".into());
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("identity debug shader"),
            source: wgpu::ShaderSource::Wgsl(IDENTITY_SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("identity debug layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("identity debug pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("identity debug pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let record_words = 24usize;
        let byte_len = self.section_count * record_words * 4;
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("identity debug output"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("identity debug staging"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("identity debug bind"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mesh_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("identity debug encoder"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("identity debug pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((self.section_count as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &staging, 0, byte_len as u64);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("identity map: {e}"))?
            .map_err(|e| format!("identity map: {e}"))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("identity mapped range: {e}"))?;
        let words: &[u32] = bytemuck::cast_slice(data.as_ref());
        let mut records = Vec::with_capacity(self.section_count);
        for mi in 0..self.section_count {
            let w = &words[mi * record_words..(mi + 1) * record_words];
            let mut samples = [0u32; 16];
            samples.copy_from_slice(&w[8..24]);
            records.push(IdentityRecord {
                gi: self.scene.mesh_indices[mi],
                grid: [w[0] as i32, w[1] as i32, w[2] as i32],
                palette_len: w[3],
                checksum: w[4],
                origin: [
                    f32::from_bits(w[5]),
                    f32::from_bits(w[6]),
                    f32::from_bits(w[7]),
                ],
                samples,
            });
        }
        drop(data);
        staging.unmap();
        Ok(records)
    }

    /// Re-upload one changed section. The caller should re-run [`Self::mesh_all`]
    /// (or a future dirty-list mesh pass) afterwards.
    pub fn upload_section(&self, queue: &wgpu::Queue, index: usize, input: &SectionInput) {
        let offset = index * std::mem::size_of::<SectionInput>();
        queue.write_buffer(&self.section_buf, offset as u64, struct_bytes(input));
    }

    pub fn write_scene(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        camera: Vec3,
        max_distance: f32,
    ) {
        let scene = SceneUniform {
            view_proj: view_proj.to_cols_array_2d(),
            center: [
                self.scene.center[0],
                self.scene.center[1],
                self.scene.center[2],
                0.0,
            ],
            camera: [camera.x, camera.y, camera.z, 1.0],
            params: [
                self.scene.scale,
                max_distance,
                self.section_count as f32,
                self.texture_size as f32,
            ],
            slots: [
                0,
                self.total_vertices,
                self.total_indices,
                if self.grid_mode { 1 } else { 0 },
            ],
        };
        queue.write_buffer(&self.scene_buf, 0, bytemuck::bytes_of(&scene));
    }

    /// Records the culling pass and indirect render pass into `encoder`.
    /// Set `readback` on (roughly) one frame per second to copy the HUD stats
    /// and timestamp results into staging buffers. Returns nothing; call
    /// [`Self::collect_stats`] after the queue submission.
    pub fn render_frame(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        view_proj: Mat4,
        camera: Vec3,
        max_distance: f32,
        readback: bool,
    ) {
        self.write_scene(queue, view_proj, camera, max_distance);
        encoder.clear_buffer(
            &self.indirect_buf,
            0,
            Some((self.section_count * std::mem::size_of::<DrawArgs>()) as u64),
        );
        encoder.clear_buffer(&self.stats_buf, 0, Some(16));

        let cull_ts = self
            .query_set
            .as_ref()
            .map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu-driven cull"),
                timestamp_writes: cull_ts,
            });
            pass.set_pipeline(&self.cull_pipeline);
            pass.set_bind_group(0, &self.cull_bind, &[]);
            pass.dispatch_workgroups((self.section_count as u32).div_ceil(64), 1, 1);
        }

        let render_ts = self
            .query_set
            .as_ref()
            .map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("indirect terrain pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.035,
                            g: 0.045,
                            b: 0.07,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: render_ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.render_bind, &[]);
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            if self.caps.multi_draw {
                pass.multi_draw_indexed_indirect(&self.indirect_buf, 0, self.section_count as u32);
            } else {
                for i in 0..self.section_count {
                    pass.draw_indexed_indirect(
                        &self.indirect_buf,
                        (i * std::mem::size_of::<DrawArgs>()) as u64,
                    );
                }
            }
            let _ = (width, height);
        }

        if readback {
            if let (Some(qs), Some(resolve)) = (&self.query_set, &self.timestamp_resolve) {
                encoder.resolve_query_set(qs, 0..4, resolve, 0);
                if let Some(staging) = &self.timestamp_staging {
                    encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 32);
                }
            }
            encoder.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_staging, 0, 16);
        }
        self.frame_index += 1;
    }

    pub fn collect_stats(&mut self, device: &wgpu::Device) {
        let stats = read_buffer(device, &self.stats_staging, 16);
        let vals: Vec<u32> = stats
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        self.stats.drawn = vals[0];
        self.stats.overflow = vals[1];
        self.stats.empty = vals[2];
        if let Some(staging) = &self.timestamp_staging {
            let ts_bytes = read_buffer(device, staging, 32);
            let ts: Vec<u64> = ts_bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let period = self.timestamp_period_ns as f64;
            let cull_valid = ts[1] >= ts[0];
            let render_valid = ts[3] >= ts[2];
            let cull = if cull_valid {
                (ts[1] - ts[0]) as f64 * period / 1e6
            } else {
                0.0
            };
            let render = if render_valid {
                (ts[3] - ts[2]) as f64 * period / 1e6
            } else {
                0.0
            };
            self.stats.render_valid = render_valid;
            self.stats.frame_ms = (cull + render) as f32;
        }
        self.stats.readback_age = 0;
        self.stats.valid = true;
        {
            println!(
                "GPU stats: drawn {}/{} culled {}, overflow {}, cull+draw {:.3} ms",
                self.stats.drawn,
                self.section_count,
                self.section_count.saturating_sub(self.stats.drawn as usize),
                self.stats.overflow,
                self.stats.frame_ms
            );
        }
    }

    pub fn section_count(&self) -> usize {
        self.section_count
    }

    pub fn mesh_memory_mib(&self) -> f64 {
        self.mesh_memory_bytes as f64 / (1024.0 * 1024.0)
    }
}

// ---------------------------------------------------------------------------
// Scene loading
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SpriteTexture {
    pub layer: u16,
    pub width: u16,
    pub height: u16,
    pub rgba: Vec<u8>,
}

pub struct SceneData {
    pub world_name: String,
    pub data_versions: Vec<i32>,
    pub sections: Vec<SectionSource>,
    pub table: Box<ModelTable>,
    pub center: [f32; 3],
    pub scale: f32,
    pub surface_y: f32,
    pub player_surface_y: f32,
    pub player_eye: [f32; 3],
    pub player_target: [f32; 3],
    pub grid_sections: Vec<SectionInput>,
    pub grid_dims: [u32; 3],
    pub grid_origin: [i32; 3],
    pub mesh_indices: Vec<u32>,
    /// State id (1-based) -> block-state name, for diagnostics.
    pub state_names: Vec<String>,
    pub sprite_textures: Vec<SpriteTexture>,
    pub texture_size: u32,
    pub texture_animated: usize,
    pub texture_oversized: usize,
    pub texture_missing: usize,
    pub grid_missing_columns: usize,
    pub total_columns: usize,
    pub loaded_sections: usize,
    pub skipped_enclosed: usize,
}

pub fn load_scene(
    world: &Path,
    count: usize,
    grid: usize,
    layers: usize,
    y_min: i32,
    y_max: i32,
    center_chunk: Option<(i32, i32)>,
    assets: &AssetStore,
) -> Result<SceneData, String> {
    let candidates = discover_region_dirs(world);
    let (region_dir, _, files) = candidates
        .first()
        .cloned()
        .ok_or_else(|| format!("no region directories under {}", world.display()))?;
    println!("region dir {} ({} files)", region_dir.display(), files);
    let center = center_chunk.unwrap_or((0, 0));
    let radius: i32 = if grid > 0 { (grid as i32 / 2) + 2 } else { 12 };
    let mut stems = Vec::new();
    let region_min_x = (center.0 - radius).div_euclid(32);
    let region_max_x = (center.0 + radius).div_euclid(32);
    let region_min_z = (center.1 - radius).div_euclid(32);
    let region_max_z = (center.1 + radius).div_euclid(32);
    for rx in region_min_x..=region_max_x {
        for rz in region_min_z..=region_max_z {
            let stem = format!("r.{rx}.{rz}");
            if region_dir.join(format!("{stem}.mca")).exists() {
                stems.push(stem);
            }
        }
    }
    let mut loaded = load_world(&LoadOptions {
        region_dir: region_dir.clone(),
        region_filter: if stems.is_empty() { None } else { Some(stems) },
        max_regions: None,
        target_sections: 1_000_000,
        center_chunk: Some(center),
        chunk_radius: radius,
        keep_non_air: true,
    })?;
    if loaded.sections.is_empty() {
        loaded = load_world(&LoadOptions {
            region_dir,
            region_filter: None,
            max_regions: None,
            target_sections: 20_000,
            center_chunk: None,
            chunk_radius: 0,
            keep_non_air: true,
        })?;
    }
    println!(
        "fastanvil: {}; parse errors {}",
        loaded.fastanvil_note, loaded.parse_errors
    );
    let (selected, missing_columns, skipped_enclosed) = if grid > 0 {
        select_full_columns(&loaded, grid, layers, y_min, y_max, center)
    } else {
        (select_sections(&loaded, count, center), 0, 0)
    };
    if selected.is_empty() {
        return Err("no sections selected".into());
    }
    if grid > 0 {
        println!(
            "grid: {grid}x{grid} chunk columns, y={y_min}..={y_max}, layers={}, selected {} meshed sections ({} columns missing)",
            if layers == 0 {
                "full".to_string()
            } else {
                layers.to_string()
            },
            selected.len(),
            missing_columns
        );
    }
    let sections: Vec<SectionSource> = selected
        .iter()
        .map(|&i| loaded.sections[i].clone())
        .collect();
    let mut hist = vec![0u64; loaded.registry.states.len() + 1];
    for src in &sections {
        for &local in &src.indices {
            if let Some(&state) = src.palette.get(local as usize) {
                hist[state as usize] += 1;
            }
        }
    }
    let mut hs: Vec<(u64, &str)> = hist
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, &c)| (c, loaded.registry.states[i - 1].name.as_str()))
        .collect();
    hs.sort_unstable_by_key(|&(c, _)| std::cmp::Reverse(c));
    println!("block histogram (top 20):");
    for (c, name) in hs.iter().take(20) {
        println!("  {name}: {c}");
    }
    let (table, real_stats) = build_real_model_table(assets, &loaded.registry)?;
    println!(
        "real models: assets={} blockstates={} variants={} multipart_cases={}",
        real_stats.source,
        real_stats.blockstate_files,
        real_stats.variant_keys,
        real_stats.multipart_cases
    );
    println!(
        "real models: states {}/{} resolved ({} missing), {} models, {} faces, {} sprites, {} missing textures, {} clamped vertices, table {:.1} KiB",
        real_stats.states_resolved,
        real_stats.states_total,
        real_stats.states_missing,
        real_stats.models,
        real_stats.faces,
        real_stats.sprites,
        real_stats.missing_textures,
        real_stats.clamped_vertices,
        real_stats.table_bytes as f64 / 1024.0
    );
    if real_stats.skipped_rotated > 0 {
        println!(
            "real models: {} non-axis-aligned (rotated) faces skipped",
            real_stats.skipped_rotated
        );
    }
    println!(
        "model table GPU mirror: {:.1} KiB (fixed stride)",
        real_stats.gpu_table_bytes as f64 / 1024.0
    );

    const MAX_TEXTURE_LAYER: u32 = 256;
    let mut sprite_textures = Vec::new();
    let mut texture_animated = 0usize;
    let mut texture_oversized = 0usize;
    let mut texture_missing = 0usize;
    for info in &real_stats.sprite_info {
        let Some((ns, path)) = info.path.split_once(':') else {
            texture_missing += 1;
            continue;
        };
        let png_key = format!("{ns}:textures/{path}.png");
        let Some(bytes) = assets.get(&png_key) else {
            texture_missing += 1;
            continue;
        };
        let Ok(image) = image::load_from_memory(bytes) else {
            texture_missing += 1;
            continue;
        };
        let mut rgba = image.to_rgba8();
        if info.animated {
            texture_animated += 1;
            let w = info.width as u32;
            rgba = image::imageops::crop_imm(&rgba, 0, 0, w, w).to_image();
        }
        let (mut w, mut h) = rgba.dimensions();
        if w > MAX_TEXTURE_LAYER || h > MAX_TEXTURE_LAYER {
            texture_oversized += 1;
            let scale = (MAX_TEXTURE_LAYER as f32 / w.max(h) as f32).min(1.0);
            let nw = ((w as f32 * scale) as u32).max(1);
            let nh = ((h as f32 * scale) as u32).max(1);
            rgba = image::imageops::resize(&rgba, nw, nh, image::imageops::FilterType::Nearest);
            w = nw;
            h = nh;
        }
        sprite_textures.push(SpriteTexture {
            layer: info.layer,
            width: w as u16,
            height: h as u16,
            rgba: rgba.into_raw(),
        });
    }
    let texture_size = sprite_textures
        .iter()
        .map(|s| s.width.max(s.height) as u32)
        .max()
        .unwrap_or(1)
        .max(1)
        .next_power_of_two();
    println!(
        "textures: {} sprites, {texture_size}x{texture_size} x {} layers = {:.1} MiB, animated={}, oversized(downscaled)={}, missing={}",
        sprite_textures.len(),
        sprite_textures.len(),
        (texture_size as f64 * texture_size as f64 * 4.0 * sprite_textures.len() as f64)
            / (1024.0 * 1024.0),
        texture_animated,
        texture_oversized,
        texture_missing
    );

    let sy_min = y_min.div_euclid(16);
    let sy_max = y_max.div_euclid(16);
    let (grid_sections, grid_dims, grid_origin, mesh_indices) = if grid > 0 {
        let dims = [grid as u32, (sy_max - sy_min + 1) as u32, grid as u32];
        let origin = [
            center.0 - grid as i32 / 2,
            sy_min,
            center.1 - grid as i32 / 2,
        ];
        let total = dims[0] as usize * dims[1] as usize * dims[2] as usize;
        let mut grid_sections = alloc_vec_air(total);
        let mut present: HashMap<(i32, i8, i32), usize> = HashMap::new();
        for (i, s) in loaded.sections.iter().enumerate() {
            present.insert((s.chunk_x, s.section_y, s.chunk_z), i);
        }
        for ly in 0..dims[1] as i32 {
            for lz in 0..dims[2] as i32 {
                for lx in 0..dims[0] as i32 {
                    let gx = origin[0] + lx;
                    let gy = origin[1] + ly;
                    let gz = origin[2] + lz;
                    let gi = ((ly as usize * dims[2] as usize + lz as usize) * dims[0] as usize
                        + lx as usize) as usize;
                    if let Some(&li) = present.get(&(gx, gy as i8, gz)) {
                        grid_sections[gi] = loaded.sections[li].to_input();
                    }
                }
            }
        }
        let mut mesh_indices = Vec::with_capacity(selected.len());
        for &si in &selected {
            let s = &loaded.sections[si];
            let lx = s.chunk_x - origin[0];
            let ly = s.section_y as i32 - origin[1];
            let lz = s.chunk_z - origin[2];
            let gi = ((ly as usize * dims[2] as usize + lz as usize) * dims[0] as usize
                + lx as usize) as u32;
            mesh_indices.push(gi);
        }
        (grid_sections, dims, origin, mesh_indices)
    } else {
        (Vec::new(), [0, 0, 0], [0, 0, 0], Vec::new())
    };

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for s in &sections {
        for (axis, origin) in [
            (0, s.chunk_x as f32 * 16.0),
            (1, s.section_y as f32 * 16.0),
            (2, s.chunk_z as f32 * 16.0),
        ] {
            min[axis] = min[axis].min(origin);
            max[axis] = max[axis].max(origin + 16.0);
        }
    }
    let mut center = [0.0; 3];
    let mut extent = 1.0f32;
    for i in 0..3 {
        center[i] = (min[i] + max[i]) * 0.5;
        extent = extent.max(max[i] - min[i]);
    }
    let scale = 4.0 / extent;
    let surface_y = (max[1] - center[1]) * scale;
    // Player framing: the highest terrain near the centre, with a modest
    // eye height, looking down into the scene. The exact centre is often
    // ocean/air in this world, so this is the robust fallback.
    let player_eye = [0.0, (max[1] + 1.6 - center[1]) * scale, 2.0];
    let player_target = [0.0, player_eye[1] - 1.35, 0.0];
    let player_surface_y = (max[1] - center[1]) * scale;
    let selected_count = sections.len();
    Ok(SceneData {
        world_name: world.display().to_string(),
        data_versions: loaded.data_versions,
        sections,
        table,
        center,
        scale,
        surface_y,
        player_surface_y,
        player_eye,
        player_target,
        grid_sections,
        grid_dims,
        grid_origin,
        mesh_indices,
        state_names: loaded
            .registry
            .states
            .iter()
            .map(|s| s.name.clone())
            .collect(),
        sprite_textures,
        texture_size,
        texture_animated,
        texture_oversized,
        texture_missing,
        grid_missing_columns: missing_columns,
        total_columns: if grid > 0 {
            grid * grid
        } else {
            selected_count
        },
        loaded_sections: loaded.sections.len(),
        skipped_enclosed,
    })
}

fn alloc_vec_air(n: usize) -> Vec<SectionInput> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(SectionInput::air());
    }
    v
}

fn select_full_columns(
    world: &crate::world::LoadedWorld,
    grid: usize,
    layers: usize,
    y_min: i32,
    y_max: i32,
    center: (i32, i32),
) -> (Vec<usize>, usize, usize) {
    let sy_min = y_min.div_euclid(16);
    let sy_max = y_max.div_euclid(16);
    let mut by_chunk: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut fully_solid: HashMap<(i32, i32, i8), bool> = HashMap::new();
    for (i, s) in world.sections.iter().enumerate() {
        by_chunk.entry((s.chunk_x, s.chunk_z)).or_default().push(i);
        if s.solid_blocks == 4096 {
            fully_solid.insert((s.chunk_x, s.chunk_z, s.section_y), true);
        }
    }
    let half = grid as i32 / 2;
    let x0 = center.0 - half;
    let z0 = center.1 - half;
    let mut out = Vec::new();
    let mut missing_columns = 0usize;
    let mut skipped_enclosed = 0usize;
    for x in x0..x0 + grid as i32 {
        for z in z0..z0 + grid as i32 {
            let Some(indices) = by_chunk.get(&(x, z)) else {
                missing_columns += 1;
                continue;
            };
            let mut col: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|&i| {
                    let sy = world.sections[i].section_y as i32;
                    sy >= sy_min && sy <= sy_max
                })
                .collect();
            if col.is_empty() {
                missing_columns += 1;
                continue;
            }
            col.sort_by_key(|&i| std::cmp::Reverse(world.sections[i].section_y));
            if layers > 0 {
                col.truncate(layers);
            }
            for idx in col {
                let s = &world.sections[idx];
                let enclosed = s.solid_blocks == 4096
                    && [
                        (s.chunk_x - 1, s.chunk_z, s.section_y),
                        (s.chunk_x + 1, s.chunk_z, s.section_y),
                        (s.chunk_x, s.chunk_z - 1, s.section_y),
                        (s.chunk_x, s.chunk_z + 1, s.section_y),
                        (s.chunk_x, s.chunk_z, s.section_y - 1),
                        (s.chunk_x, s.chunk_z, s.section_y + 1),
                    ]
                    .iter()
                    .all(|key| fully_solid.get(key).copied().unwrap_or(false));
                if enclosed {
                    skipped_enclosed += 1;
                } else {
                    out.push(idx);
                }
            }
        }
    }
    (out, missing_columns, skipped_enclosed)
}

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------

pub fn caps_from_adapter(adapter: &wgpu::Adapter) -> Caps {
    let info = adapter.get_info();
    let f = adapter.features();
    let d = adapter.get_downlevel_capabilities();
    let l = adapter.limits();
    let mut name = [0u8; 64];
    let bytes = info.name.as_bytes();
    let n = bytes.len().min(name.len());
    name[..n].copy_from_slice(&bytes[..n]);
    Caps {
        backend: info.backend,
        adapter: name,
        multi_draw_indirect_count: f.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        indirect_first_instance: f.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        timestamp_query: f.contains(wgpu::Features::TIMESTAMP_QUERY),
        immediates: f.contains(wgpu::Features::IMMEDIATES),
        indirect_execution: d.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION),
        max_storage_buffers: l.max_storage_buffers_per_shader_stage,
        max_storage_binding: l.max_storage_buffer_binding_size,
        max_buffer_size: l.max_buffer_size,
        multi_draw: d.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION),
    }
}

pub fn print_caps(caps: &Caps) {
    let name_end = caps
        .adapter
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(caps.adapter.len());
    let name = String::from_utf8_lossy(&caps.adapter[..name_end]);
    println!("adapter: {name} ({:?})", caps.backend);
    println!(
        "  multi_draw_indirect (core indirect execution): {}",
        caps.multi_draw
    );
    println!(
        "  MULTI_DRAW_INDIRECT_COUNT: {}",
        caps.multi_draw_indirect_count
    );
    println!(
        "  INDIRECT_FIRST_INSTANCE: {}",
        caps.indirect_first_instance
    );
    println!("  TIMESTAMP_QUERY: {}", caps.timestamp_query);
    println!("  IMMEDIATES: {}", caps.immediates);
    println!(
        "  downlevel INDIRECT_EXECUTION: {}",
        caps.indirect_execution
    );
    println!(
        "  max_storage_buffers_per_shader_stage: {}",
        caps.max_storage_buffers
    );
    println!(
        "  max_storage_buffer_binding_size: {:.1} MiB",
        caps.max_storage_binding as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  max_buffer_size: {:.1} MiB",
        caps.max_buffer_size as f64 / (1024.0 * 1024.0)
    );
}

// ---------------------------------------------------------------------------
// HUD
// ---------------------------------------------------------------------------

struct Hud {
    total: usize,
    total_columns: usize,
    loaded_sections: usize,
    mesh_faces: u64,
    mesh_nonempty: usize,
    slot_faces: usize,
    stats: GpuStats,
    mesh_ms: f64,
    memory_mib: f64,
    draw_mode: &'static str,
    have_stats: bool,
    camera: &'static str,
    zoom: f32,
    fly_speed: f32,
    fps: Option<f32>,
}

fn draw_hud(ui: &mut egui::Ui, hud: &Hud) {
    egui::Frame::NONE
        .fill(Color32::from_black_alpha(195))
        .inner_margin(egui::Margin::same(18))
        .corner_radius(14.0)
        .show(ui, |ui| {
            ui.label(
                RichText::new("GPU-Driven Terrain")
                    .size(50.0)
                    .strong()
                    .color(Color32::from_rgb(120, 220, 255)),
            );
            ui.label(
                RichText::new(
                    "persistent meshes | GPU culling | indirect draws | no mesh readback",
                )
                .size(19.0)
                .color(Color32::from_gray(205)),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(330.0);
                    ui.label(RichText::new("Sections").size(24.0).color(Color32::WHITE));
                    ui.label(
                        RichText::new(format!(
                            "{} columns / {} loaded",
                            hud.total_columns, hud.loaded_sections
                        ))
                        .size(22.0)
                        .color(Color32::from_gray(215)),
                    );
                    ui.label(
                        RichText::new(format!("{} meshed sections", hud.total))
                            .size(28.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} non-empty / {} faces",
                            hud.mesh_nonempty, hud.mesh_faces
                        ))
                        .size(20.0)
                        .color(Color32::from_gray(210)),
                    );
                    if hud.have_stats {
                        let culled = hud.total.saturating_sub(hud.stats.drawn as usize);
                        ui.label(
                            RichText::new(format!("{} drawn", hud.stats.drawn))
                                .size(26.0)
                                .color(Color32::from_rgb(150, 255, 170)),
                        );
                        ui.label(
                            RichText::new(format!("{} culled", culled))
                                .size(26.0)
                                .color(Color32::from_rgb(255, 190, 120)),
                        );
                        if hud.stats.overflow > 0 {
                            ui.label(
                                RichText::new(format!("{} slot overflow", hud.stats.overflow))
                                    .size(22.0)
                                    .color(Color32::RED),
                            );
                        }
                    } else {
                        ui.label(
                            RichText::new("GPU counts pending...")
                                .size(22.0)
                                .color(Color32::from_gray(170)),
                        );
                    }
                });
                ui.add_space(40.0);
                ui.vertical(|ui| {
                    ui.set_width(420.0);
                    ui.label(RichText::new("Timing").size(24.0).color(Color32::WHITE));
                    ui.label(
                        RichText::new(format!("mesh {:.2} ms (one-time)", hud.mesh_ms))
                            .size(26.0)
                            .color(Color32::from_rgb(255, 205, 110)),
                    );
                    if hud.have_stats {
                        let label = if hud.stats.render_valid {
                            format!(
                                "frame {:.3} ms (cull+draw, GPU timestamp)",
                                hud.stats.frame_ms
                            )
                        } else {
                            format!(
                                "cull {:.3} ms (render timestamp reordered)",
                                hud.stats.frame_ms
                            )
                        };
                        ui.label(
                            RichText::new(label)
                                .size(26.0)
                                .color(Color32::from_rgb(120, 220, 255)),
                        );
                    }
                    ui.label(
                        RichText::new(format!(
                            "{:.1} MiB mesh | {} faces/section",
                            hud.memory_mib, hud.slot_faces
                        ))
                        .size(23.0)
                        .color(Color32::from_gray(215)),
                    );
                    let camera_line = if hud.camera == "fly" {
                        format!("camera: fly | fly speed {:.1} u/s", hud.fly_speed)
                    } else {
                        format!("camera: orbit | zoom {:.1}", hud.zoom)
                    };
                    ui.label(
                        RichText::new(format!(
                            "{} | {}",
                            camera_line,
                            hud.fps.map(|f| format!("{f:.0} fps")).unwrap_or_default()
                        ))
                        .size(20.0)
                        .color(Color32::from_gray(200)),
                    );
                    ui.label(
                        RichText::new(hud.draw_mode)
                            .size(17.0)
                            .color(Color32::from_gray(170)),
                    );
                });
            });
        });
}

// ---------------------------------------------------------------------------
// Windowed demo
// ---------------------------------------------------------------------------

struct App {
    opts: Options,
    scene: Option<SceneData>,
    window: Option<WindowState>,
}

struct WindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    terrain: GpuDrivenTerrain,
    depth: wgpu::TextureView,
    angle: f32,
    last: Instant,
    opts: Options,
    render_started: bool,
    occluded_printed: bool,
    orbit_zoom: f32,
    zoom_target: f32,
    fly_enabled: bool,
    fly: FlyCamera,
    keys: HashSet<KeyCode>,
    mouse_look: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
    fps: f32,
}

impl WindowState {
    /// Current orbit eye/target, matching the orbit branch in `render`.
    fn current_orbit_view(&self) -> (Vec3, Vec3) {
        let yaw = (self.opts.orbit_yaw + self.angle).to_radians();
        let pitch = self.opts.orbit_pitch.to_radians();
        let target = if self.orbit_zoom <= 0.01 {
            Vec3::ZERO
        } else {
            Vec3::new(0.0, self.terrain.scene.surface_y * 0.8, 0.0)
        };
        let dir = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        );
        (target + dir * self.orbit_zoom, target)
    }

    fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        self.depth = create_depth(&self.device, w, h);
    }

    fn render(&mut self) -> Result<(), Box<dyn Error>> {
        if !self.render_started {
            self.render_started = true;
            println!("render loop started");
        }
        let now = Instant::now();
        let dt = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        self.angle += dt * 0.5;
        if dt > 0.0 {
            self.fps = self.fps * 0.9 + (1.0 / dt) * 0.1;
        }
        self.orbit_zoom += (self.zoom_target - self.orbit_zoom) * (dt * 12.0).min(1.0);
        if self.fly_enabled {
            let key = |c| self.keys.contains(&c);
            let input = FlyInput {
                forward: (key(KeyCode::KeyW) as i32 - key(KeyCode::KeyS) as i32) as f32,
                strafe: (key(KeyCode::KeyD) as i32 - key(KeyCode::KeyA) as i32) as f32,
                up: (key(KeyCode::Space) as i32
                    - (key(KeyCode::ShiftLeft) || key(KeyCode::ShiftRight)) as i32)
                    as f32,
            };
            self.fly.step(dt, input);
        }
        let (eye, target, near, far, cull_distance) = if self.fly_enabled {
            let forward = self.fly.forward();
            (
                self.fly.position,
                self.fly.position + forward,
                0.001,
                100.0,
                self.opts.max_distance,
            )
        } else {
            let yaw = (self.opts.orbit_yaw + self.angle).to_radians();
            let pitch = self.opts.orbit_pitch.to_radians();
            // Normal orbit frames the surface; at extreme zoom the target is
            // the scene origin so the camera can fly into it. Near scales with
            // distance so low zoom does not clip the whole scene.
            let target = if self.orbit_zoom <= 0.01 {
                Vec3::ZERO
            } else {
                Vec3::new(0.0, self.terrain.scene.surface_y * 0.8, 0.0)
            };
            let dir = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            );
            let eye = target + dir * self.orbit_zoom;
            let near = (self.orbit_zoom * 1e-4).max(1e-6);
            (eye, target, near, 100.0, self.opts.max_distance)
        };
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let aspect = self.config.width.max(1) as f32 / self.config.height.max(1) as f32;
        let proj = Mat4::perspective_rh(45f32.to_radians(), aspect, near, far);
        let view_proj = proj * view;

        let raw = self.egui_state.take_egui_input(&self.window);
        let total = self.terrain.section_count();
        let readback = self.terrain.frame_index % 30 == 0;
        let hud = Hud {
            total,
            total_columns: self.terrain.scene.total_columns,
            loaded_sections: self.terrain.scene.loaded_sections,
            mesh_faces: self.terrain.mesh_faces,
            mesh_nonempty: self.terrain.mesh_nonempty,
            slot_faces: self.terrain.slot_faces,
            stats: self.terrain.stats,
            mesh_ms: self.terrain.mesh_ms,
            memory_mib: self.terrain.mesh_memory_mib(),
            draw_mode: self.terrain.draw_mode,
            have_stats: self.terrain.stats.valid,
            camera: if self.fly_enabled { "fly" } else { "orbit" },
            zoom: self.orbit_zoom,
            fly_speed: self.fly.speed,
            fps: Some(self.fps),
        };
        let full = self.egui_ctx.run_ui(raw, |ui| draw_hud(ui, &hud));
        self.egui_state
            .handle_platform_output(&self.window, full.platform_output);
        let egui::FullOutput {
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = full;
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        let paint_jobs = self.egui_ctx.tessellate(shapes, pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                if !self.occluded_printed {
                    self.occluded_printed = true;
                    println!("surface timeout/occluded: window is not drawable in this session");
                }
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => return Err("surface validation".into()),
        };
        let view_tex = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-driven frame"),
            });
        let user_cmds = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        self.terrain.render_frame(
            &self.device,
            &self.queue,
            &mut encoder,
            &view_tex,
            &self.depth,
            self.config.width,
            self.config.height,
            view_proj,
            eye,
            cull_distance,
            readback,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gpu-driven hud pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view_tex,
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
            });
            let mut pass = pass.forget_lifetime();
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        self.queue.submit(
            user_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        if readback {
            self.terrain.collect_stats(&self.device);
            self.terrain.stats.readback_age = 0;
        } else {
            self.terrain.stats.readback_age = self.terrain.stats.readback_age.saturating_add(1);
        }
        self.queue.present(frame);
        for id in &textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        self.window.request_redraw();
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("gpu-meshing: GPU-driven terrain")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("window creation failed: {e}");
                event_loop.exit();
                return;
            }
        };
        match init_window(self.opts.clone(), self.scene.take().unwrap(), window) {
            Ok(w) => self.window = Some(w),
            Err(e) => {
                eprintln!("demo init failed: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(w) = self.window.as_mut() else {
            return;
        };
        let _ = w.egui_state.on_window_event(&w.window, &event);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => w.resize(size.width, size.height),
            WindowEvent::ScaleFactorChanged { .. } => {
                let s = w.window.inner_size();
                w.resize(s.width, s.height);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::KeyP),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                w.fly_enabled = !w.fly_enabled;
                if w.fly_enabled {
                    let (eye, target) = w.current_orbit_view();
                    let speed = if w.fly.speed <= 0.0 {
                        FlyCamera::DEFAULT_SPEED
                    } else {
                        w.fly.speed
                    };
                    w.fly = FlyCamera::from_view(eye, target, speed);
                    w.last_cursor = None;
                    println!("camera mode: fly (speed {:.1} u/s)", w.fly.speed);
                } else {
                    println!("camera mode: orbit");
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        ..
                    },
                ..
            } => match state {
                ElementState::Pressed => {
                    w.keys.insert(code);
                }
                ElementState::Released => {
                    w.keys.remove(&code);
                }
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                if w.fly_enabled {
                    w.fly.scroll_speed(dy);
                } else {
                    w.zoom_target = (w.zoom_target - dy * 0.8).clamp(0.0001, 30.0);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(last) = w.last_cursor {
                    if w.fly_enabled {
                        w.fly.look(
                            (position.x - last.x) as f32,
                            (position.y - last.y) as f32,
                        );
                    }
                }
                w.last_cursor = Some(position);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = w.render() {
                    eprintln!("render error: {e}");
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.window.request_redraw();
        }
    }
}

fn init_window(
    opts: Options,
    scene: SceneData,
    window: Arc<Window>,
) -> Result<WindowState, Box<dyn Error>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let surface = instance.create_surface(window.clone())?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(&surface),
        apply_limit_buckets: false,
    }))?;
    let caps = caps_from_adapter(&adapter);
    print_caps(&caps);
    let limits = adapter.limits();
    println!(
        "requested limits: max_buffer_size={:.1} MiB, max_storage_buffer_binding_size={:.1} MiB",
        limits.max_buffer_size as f64 / (1024.0 * 1024.0),
        limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0)
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-driven demo"),
        required_features: device_features(&caps),
        required_limits: limits,
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))?;
    let size = window.inner_size();
    let mut config = surface
        .get_default_config(&adapter, size.width.max(1), size.height.max(1))
        .ok_or("no surface config")?;
    config.present_mode = wgpu::PresentMode::Fifo;
    surface.configure(&device, &config);
    window.set_visible(true);
    window.set_minimized(false);
    window.focus_window();
    println!(
        "window: visible={:?} minimized={:?} size={}x{}",
        window.is_visible(),
        window.is_minimized(),
        config.width,
        config.height
    );
    let depth = create_depth(&device, config.width, config.height);
    let egui_ctx = egui::Context::default();
    egui_ctx.set_visuals(egui::Visuals::dark());
    let egui_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        &window,
        Some(window.scale_factor() as f32),
        None,
        None,
    );
    let egui_renderer = egui_wgpu::Renderer::new(
        &device,
        config.format,
        egui_wgpu::RendererOptions::default(),
    );
    let mut terrain = GpuDrivenTerrain::new(
        &device,
        &queue,
        scene,
        opts.slot_faces,
        opts.max_distance,
        caps,
        config.format,
    )?;
    terrain.mesh_all(&device, &queue)?;
    println!(
        "GPU mesh: {:.2} ms, {} sections, {:.1} MiB mesh memory, {}",
        terrain.mesh_ms,
        terrain.section_count(),
        terrain.mesh_memory_mib(),
        terrain.draw_mode
    );
    let initial_player_camera = opts.player_camera;
    let initial_zoom = opts.orbit_zoom;
    let orbit_target = Vec3::new(0.0, terrain.scene.surface_y * 0.8, 0.0);
    let oy = opts.orbit_yaw.to_radians();
    let op = opts.orbit_pitch.to_radians();
    let odir = Vec3::new(oy.sin() * op.cos(), op.sin(), oy.cos() * op.cos());
    let orbit_eye = orbit_target + odir * initial_zoom;
    let initial_fly = FlyCamera::from_view(orbit_eye, orbit_target, FlyCamera::DEFAULT_SPEED);
    Ok(WindowState {
        window,
        surface,
        config,
        device,
        queue,
        egui_ctx,
        egui_state,
        egui_renderer,
        terrain,
        depth,
        angle: 0.0,
        last: Instant::now(),
        opts,
        render_started: false,
        occluded_printed: false,
        orbit_zoom: initial_zoom,
        zoom_target: initial_zoom,
        fly_enabled: initial_player_camera,
        fly: initial_fly,
        keys: HashSet::new(),
        mouse_look: false,
        last_cursor: None,
        fps: 0.0,
    })
}

fn device_features(caps: &Caps) -> wgpu::Features {
    let mut features = wgpu::Features::empty();
    if caps.timestamp_query {
        features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if caps.indirect_first_instance {
        features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
    }
    features
}

pub fn run(opts: Options) -> Result<(), Box<dyn Error>> {
    let assets = match &opts.assets {
        Some(path) => AssetStore::open(path)?,
        None => AssetStore::auto_detect()?,
    };
    let scene = load_scene(
        &opts.world,
        opts.sections,
        opts.grid,
        opts.layers,
        opts.y_min,
        opts.y_max,
        opts.center_chunk,
        &assets,
    )?;
    println!(
        "scene: {} sections from {}, data versions {:?}",
        scene.sections.len(),
        scene.world_name,
        scene.data_versions
    );
    println!(
        "player camera: surface_y={:.3}, eye_y={:.3}, normalized scale={:.5}, far={:.2}, cull=12",
        scene.player_surface_y,
        scene.player_surface_y + 1.6 * scene.scale,
        scene.scale,
        4.0 * core::f32::consts::SQRT_2 * 1.5
    );
    if let Some(frames) = opts.smoke {
        return run_smoke(&opts, scene, frames);
    }
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        opts,
        scene: Some(scene),
        window: None,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Headless smoke
// ---------------------------------------------------------------------------

fn cpu_checksum(input: &SectionInput) -> u32 {
    let mut sum = 0u32;
    for &idx in &input.indices {
        let state = if idx < input.palette_len {
            input.palette[idx as usize]
        } else {
            0
        };
        sum = sum.wrapping_mul(31).wrapping_add(state);
    }
    sum
}

fn print_grass_tint(terrain: &GpuDrivenTerrain) {
    let Some(pos) = terrain
        .scene
        .state_names
        .iter()
        .position(|n| n == "minecraft:grass_block")
    else {
        return;
    };
    let state = (pos + 1) as u32;
    let Some(mapping) = terrain
        .scene
        .table
        .mappings
        .iter()
        .find(|m| m.state == state)
    else {
        println!("grass tint: state {state} has no mapping");
        return;
    };
    let model = terrain.scene.table.models[mapping.model as usize];
    println!(
        "grass tint: state={state} model={} tint_color=#{:06x}",
        mapping.model,
        terrain
            .scene
            .sections
            .first()
            .map_or(0, |s| s.to_input().tint_color & 0xffffff)
    );
    for face in &terrain.scene.table.faces
        [model.face_start as usize..(model.face_start + model.face_count) as usize]
    {
        let color = if face.tint_index() >= 0 {
            terrain
                .scene
                .sections
                .first()
                .map_or(0xffff_ffff, |s| s.to_input().tint_color)
        } else {
            0xffff_ffff
        };
        let rgb = [color & 0xff, (color >> 8) & 0xff, (color >> 16) & 0xff];
        println!(
            "  face dir={} layer={} tint_index={} packed_color=#{:06x} rgb_srgb=({},{},{})",
            face.normal_code(),
            face.sprite_layer(),
            face.tint_index(),
            color & 0xffffff,
            rgb[0],
            rgb[1],
            rgb[2]
        );
    }
}

fn print_identity_report(terrain: &GpuDrivenTerrain, records: &[IdentityRecord]) {
    let dims = terrain.scene.grid_dims;
    let origin = terrain.scene.grid_origin;
    let mut bad = 0usize;
    for (mi, rec) in records.iter().enumerate() {
        let gi = terrain.scene.mesh_indices[mi];
        let ix = (gi % dims[0]) as i32;
        let iz = ((gi / dims[0]) % dims[2]) as i32;
        let iy = (gi / (dims[0] * dims[2])) as i32;
        let source = &terrain.scene.sections[mi];
        let expected_input = source.to_input();
        let expected_grid = [origin[0] + ix, origin[1] + iy, origin[2] + iz];
        let expected_origin = [
            source.chunk_x as f32 * 16.0,
            source.section_y as f32 * 16.0,
            source.chunk_z as f32 * 16.0,
        ];
        let expected_checksum = cpu_checksum(&expected_input);
        let mut expected_samples = [0u32; 16];
        for (ly, slot) in expected_samples.iter_mut().enumerate() {
            let idx = shared_mesh::block_index(8, ly as i32, 8);
            let local = expected_input.indices[idx];
            *slot = if local < expected_input.palette_len {
                expected_input.palette[local as usize]
            } else {
                0
            };
        }
        let grid_ok = rec.grid == expected_grid;
        let origin_ok = rec.origin == expected_origin;
        let checksum_ok =
            rec.checksum == expected_checksum && rec.palette_len == expected_input.palette_len;
        let samples_ok = rec.samples == expected_samples;
        if !(grid_ok && origin_ok && checksum_ok && samples_ok) {
            bad += 1;
            if bad <= 12 {
                println!(
                    "IDENTITY MISMATCH mi={mi} gi={gi} gpu_grid={:?} cpu_grid={:?} gpu_origin={:?} cpu_origin={:?} gpu_pal={} cpu_pal={} gpu_sum={:#x} cpu_sum={:#x} samples_ok={samples_ok}",
                    rec.grid,
                    expected_grid,
                    rec.origin,
                    expected_origin,
                    rec.palette_len,
                    expected_input.palette_len,
                    rec.checksum,
                    expected_checksum
                );
            }
        }
        if mi < 5 {
            println!(
                "identity mi={mi} gi={gi} grid={:?} origin={:?} pal={} checksum={:#x}",
                rec.grid, rec.origin, rec.palette_len, rec.checksum
            );
        }
    }
    println!(
        "identity: {} sections checked, {} mismatches",
        records.len(),
        bad
    );

    // Decode the GPU-fetched x=8,z=8 column for the player-area chunk.
    let (cx, cz) = (6259, 6269);
    for (mi, rec) in records.iter().enumerate() {
        let source = &terrain.scene.sections[mi];
        if source.chunk_x != cx || source.chunk_z != cz {
            continue;
        }
        let sy = source.section_y;
        println!(
            "gpu column chunk=({cx},{cz}) section_y={sy} gi={} grid={:?} origin={:?}",
            rec.gi, rec.grid, rec.origin
        );
        for (ly, &state) in rec.samples.iter().enumerate() {
            let name = if state == 0 {
                "minecraft:air"
            } else {
                terrain
                    .scene
                    .state_names
                    .get(state as usize - 1)
                    .map(String::as_str)
                    .unwrap_or("?")
            };
            println!(
                "  y={:4} state={state:5} {name}",
                sy as i32 * 16 + ly as i32
            );
        }
    }
}

fn run_smoke(opts: &Options, scene: SceneData, frames: usize) -> Result<(), Box<dyn Error>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))?;
    let caps = caps_from_adapter(&adapter);
    print_caps(&caps);
    let limits = adapter.limits();
    println!(
        "requested limits: max_buffer_size={:.1} MiB, max_storage_buffer_binding_size={:.1} MiB",
        limits.max_buffer_size as f64 / (1024.0 * 1024.0),
        limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0)
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-driven smoke"),
        required_features: device_features(&caps),
        required_limits: limits,
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))?;
    let width = 1280u32;
    let height = 720u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut terrain = GpuDrivenTerrain::new(
        &device,
        &queue,
        scene,
        opts.slot_faces,
        opts.max_distance,
        caps,
        format,
    )?;
    if std::env::var("MC_IDENTITY").ok().as_deref() == Some("1") {
        let records = terrain.debug_identity(&device, &queue)?;
        print_identity_report(&terrain, &records);
        print_grass_tint(&terrain);
    }
    terrain.mesh_all(&device, &queue)?;
    println!(
        "GPU mesh: {:.2} ms, {} sections, {:.1} MiB, {}",
        terrain.mesh_ms,
        terrain.section_count(),
        terrain.mesh_memory_mib(),
        terrain.draw_mode
    );

    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
    let depth = create_depth(&device, width, height);
    let egui_ctx = egui::Context::default();
    egui_ctx.set_visuals(egui::Visuals::dark());
    let mut egui_renderer =
        egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
    let bytes_per_row = ((width * 4 + 255) / 256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("smoke readback"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let (eye, target, near, far, cull_distance) = if opts.player_camera {
        let p = terrain.scene.player_eye;
        let t = terrain.scene.player_target;
        (
            Vec3::from_array(p),
            Vec3::from_array(t),
            0.002,
            4.0 * core::f32::consts::SQRT_2 * 1.5,
            12.0,
        )
    } else {
        let yaw = opts.orbit_yaw.to_radians();
        let pitch = opts.orbit_pitch.to_radians();
        let target = if opts.orbit_zoom <= 0.01 {
            Vec3::ZERO
        } else {
            Vec3::new(0.0, terrain.scene.surface_y * 0.8, 0.0)
        };
        let dir = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        );
        let eye = target + dir * opts.orbit_zoom;
        let near = (opts.orbit_zoom * 1e-4).max(1e-6);
        (eye, target, near, 100.0, opts.max_distance)
    };
    let dir = (target - eye).normalize();
    println!(
        "smoke camera: {} eye=({:.3},{:.3},{:.3}) target=({:.3},{:.3},{:.3}) yaw={:.1}° pitch={:.1}° near={:.4} far={:.2} cull={:.2}",
        if opts.player_camera {
            "player"
        } else {
            "orbit"
        },
        eye.x,
        eye.y,
        eye.z,
        target.x,
        target.y,
        target.z,
        dir.x.atan2(-dir.z).to_degrees(),
        dir.y.asin().to_degrees(),
        near,
        far,
        cull_distance
    );
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let view_proj =
        Mat4::perspective_rh(45f32.to_radians(), width as f32 / height as f32, near, far) * view;
    for frame in 0..frames {
        let readback_stats = frame == 0 || frame + 1 == frames;
        let hud = Hud {
            total: terrain.section_count(),
            total_columns: terrain.scene.total_columns,
            loaded_sections: terrain.scene.loaded_sections,
            mesh_faces: terrain.mesh_faces,
            mesh_nonempty: terrain.mesh_nonempty,
            slot_faces: terrain.slot_faces,
            stats: terrain.stats,
            mesh_ms: terrain.mesh_ms,
            memory_mib: terrain.mesh_memory_mib(),
            draw_mode: terrain.draw_mode,
            have_stats: terrain.stats.valid,
            fly_speed: FlyCamera::DEFAULT_SPEED,
            camera: if opts.player_camera {
                "player"
            } else {
                "orbit"
            },
            zoom: 7.0,
            fps: None,
        };
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32, height as f32),
            )),
            ..Default::default()
        };
        let full = egui_ctx.run_ui(raw, |ui| draw_hud(ui, &hud));
        let egui::FullOutput {
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = full;
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        let jobs = egui_ctx.tessellate(shapes, pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smoke frame"),
        });
        let user_cmds = egui_renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
        terrain.render_frame(
            &device,
            &queue,
            &mut encoder,
            &color_view,
            &depth,
            width,
            height,
            view_proj,
            eye,
            cull_distance,
            readback_stats,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smoke hud"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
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
            });
            let mut pass = pass.forget_lifetime();
            egui_renderer.render(&mut pass, &jobs, &screen);
        }
        if readback_stats {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit(
            user_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        if readback_stats {
            terrain.collect_stats(&device);
        } else {
            terrain.stats.readback_age = terrain.stats.readback_age.saturating_add(1);
        }
        for id in &textures_delta.free {
            egui_renderer.free_texture(id);
        }
    }

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()?.expect("map failed");
    let data = slice.get_mapped_range()?;
    let bg = [data[0], data[1], data[2]];
    let mut non_bg = 0usize;
    let mut bright = 0usize;
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height as usize {
        for x in 0..width as usize {
            let i = y * bytes_per_row as usize + x * 4;
            let (r, g, b) = (data[i], data[i + 1], data[i + 2]);
            if (r as i32 - bg[0] as i32).abs() > 10
                || (g as i32 - bg[1] as i32).abs() > 10
                || (b as i32 - bg[2] as i32).abs() > 10
            {
                non_bg += 1;
            }
            if r > 180 && g > 180 && b > 180 {
                bright += 1;
            }
            ppm.push(r);
            ppm.push(g);
            ppm.push(b);
        }
    }
    let _ = std::fs::create_dir_all("target");
    let _ = std::fs::write("target/gpu_driven_smoke.ppm", &ppm);
    drop(data);
    readback.unmap();
    println!(
        "smoke render: {frames} frames, drawn {} / {}, overflow {}, frame {:.3} ms, {non_bg} non-bg px, {bright} text px",
        terrain.stats.drawn,
        terrain.section_count(),
        terrain.stats.overflow,
        terrain.stats.frame_ms
    );
    println!(
        "non-background fraction: {:.3}",
        non_bg as f64 / (width as f64 * height as f64)
    );
    if non_bg < 20_000 || bright < 100 {
        return Err(format!("smoke render looks empty ({non_bg}, {bright})").into());
    }
    if terrain.stats.drawn == 0 {
        return Err("GPU culling drew zero sections".into());
    }
    println!("SMOKE PASS: GPU-driven terrain rendered with indirect draws");
    Ok(())
}

// ---------------------------------------------------------------------------
// --verify: sample GPU meshing vs CPU reference
// ---------------------------------------------------------------------------

pub fn run_verify(
    world: &Path,
    assets: Option<&Path>,
    sections: usize,
    grid: usize,
    layers: usize,
    y_min: i32,
    y_max: i32,
    center_chunk: Option<(i32, i32)>,
    verify: usize,
) -> Result<(), Box<dyn Error>> {
    let assets = match assets {
        Some(path) => AssetStore::open(path)?,
        None => AssetStore::auto_detect()?,
    };
    let scene = load_scene(
        world,
        sections,
        grid,
        layers,
        y_min,
        y_max,
        center_chunk,
        &assets,
    )?;
    let n = verify.min(scene.sections.len()).max(1);
    let order = shuffled_indices(scene.sections.len(), 0xA11CE);
    println!("verify: {n} of {} sections", scene.sections.len());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-driven verify"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))?;
    let mesher = BatchMesher::new(&device, n.min(64))?;
    let mut mismatches = 0usize;
    let mut checked = 0usize;
    let mut total_faces = 0u64;
    for chunk in order[..n].chunks(mesher.capacity) {
        let inputs: Vec<SectionInput> = chunk
            .iter()
            .map(|&i| {
                let mut input = scene.sections[i].to_input();
                input.section_id = 0; // correctness path: no render-only packing
                input
            })
            .collect();
        let gpu = mesher.mesh(&device, &queue, &inputs, &scene.table)?;
        for (local, &idx) in chunk.iter().enumerate() {
            let cpu = mesh_cpu(&inputs[local], &scene.table);
            let checks = cmp::compare(
                &cpu,
                &gpu[local].vertices,
                &gpu[local].indices,
                gpu[local].overflow,
            );
            checked += 1;
            total_faces += cpu.faces() as u64;
            if let Err(e) = checks {
                mismatches += 1;
                if mismatches <= 5 {
                    let s = &scene.sections[idx];
                    println!(
                        "MISMATCH chunk({}, {}) Y={}: {} | {}",
                        s.chunk_x, s.chunk_z, s.section_y, e.summary, e.detail
                    );
                }
            }
        }
    }
    println!("verify: {checked} sections, {total_faces} faces, {mismatches} mismatches");
    if mismatches > 0 {
        return Err("verify mismatches".into());
    }
    println!("VERIFY PASS");
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry_compute(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    storage_entry(binding, read_only)
}

fn storage_entry_vertex(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn struct_bytes<T>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer, len: usize) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("map callback dropped")
        .expect("map failed");
    let data = slice.get_mapped_range().expect("map failed");
    let out = data[..len.min(data.len())].to_vec();
    drop(data);
    buffer.unmap();
    out
}

fn create_texture_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sprites: &[SpriteTexture],
    size: u32,
) -> Result<(wgpu::Texture, wgpu::TextureView, wgpu::Sampler, u64), String> {
    let size = size.max(1);
    let layers = sprites.len().max(1) as u32;
    let mut data = vec![0u8; size as usize * size as usize * 4 * layers as usize];
    if sprites.is_empty() {
        for px in data.chunks_exact_mut(4) {
            px.copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    for sprite in sprites {
        let layer = sprite.layer as usize;
        if layer >= layers as usize {
            continue;
        }
        let w = sprite.width as usize;
        let h = sprite.height as usize;
        if w == 0 || h == 0 {
            continue;
        }
        let base = layer * (size as usize * size as usize * 4);
        for y in 0..h.min(size as usize) {
            let src = y * w * 4;
            let dst = base + y * size as usize * 4;
            let row = w.min(size as usize) * 4;
            data[dst..dst + row].copy_from_slice(&sprite.rgba[src..src + row]);
        }
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain sprite array"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * 4),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("terrain sprite array view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("terrain sprite sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    Ok((texture, view, sampler, data.len() as u64))
}

fn create_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu-driven depth"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn spirv_to_wgsl(spv: &[u8]) -> Result<String, String> {
    let module = naga::front::spv::parse_u8_slice(spv, &Default::default())
        .map_err(|e| format!("naga SPIR-V parse failed: {e:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("naga validation failed: {e:?}"))?;
    naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::EXPLICIT_TYPES,
    )
    .map_err(|e| format!("naga WGSL output failed: {e:?}"))
}
