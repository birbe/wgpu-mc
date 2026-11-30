//! Interactive CPU-vs-GPU meshing demo.
//!
//! Windowed: real winit window + wgpu terrain pipeline + egui HUD.
//! `--smoke N`: headless offscreen rendering of the same terrain + HUD, so the
//! pipeline can be verified without a display.

use std::borrow::Cow;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use egui::{Color32, RichText};
use glam::{Mat4, Vec3};
use gpu_meshing_harness::cmp::{CpuMesh, mesh_cpu};
use gpu_meshing_harness::gpu_batch::BatchMesher;
use gpu_meshing_harness::gpu_driven;
use gpu_meshing_harness::terrain::{
    RenderVertex, SectionMeshRef, TerrainMesh, build_terrain, select_sections,
};
use gpu_meshing_harness::world::{
    LoadOptions, SectionSource, build_model_table, discover_region_dirs, load_world,
};
use shared_mesh::{ModelTable, SectionInput};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const DEFAULT_WORLD: &str = "/Users/river/wgpu-mc/fabric/run/saves/NewWorld";

#[derive(Clone, Debug)]
struct Opts {
    world: PathBuf,
    assets: Option<PathBuf>,
    sections: usize,
    grid: usize,
    layers: usize,
    y_min: i32,
    y_max: i32,
    center_chunk: Option<(i32, i32)>,
    sections_explicit: bool,
    grid_explicit: bool,
    cpu_seconds: f64,
    gpu_seconds: f64,
    smoke: Option<usize>,
    classic: bool,
    verify: Option<usize>,
    slot_faces: usize,
    max_distance: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_zoom: f32,
    camera_player: bool,
}

fn usage() -> &'static str {
    "demo [--world PATH] [--sections N] [--cpu-seconds S] [--gpu-seconds S] [--smoke N]\n\
     Defaults: GPU-driven mode, --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld\n\
               --assets auto-detect (fabric-loom 26.3 client jar)\n\
               --grid 24 --y-min -64 --y-max 128 (surface range)\n\
               --layers L limits each column to its top L sections (0 = full)\n\
               --slot-faces 8192 --max-distance 50 --camera orbit|player\n\
               --yaw 45 --pitch 35 --zoom 6 (orbit camera)\n\
               --sections N uses a contiguous ceil(sqrt(N)) grid\n\
     --smoke N renders N frames offscreen (no window) and exits.\n\
     --verify N compares N sections against the CPU reference.\n\
     --classic runs the old alternating CPU/GPU demo with --cpu-seconds/--gpu-seconds."
}

fn parse_args() -> Result<Opts, String> {
    let mut o = Opts {
        world: PathBuf::from(DEFAULT_WORLD),
        assets: None,
        sections: 256,
        grid: 24,
        layers: 0,
        y_min: -64,
        y_max: 128,
        center_chunk: Some((6259, 6269)),
        sections_explicit: false,
        grid_explicit: false,
        cpu_seconds: 5.0,
        gpu_seconds: 5.0,
        smoke: None,
        classic: false,
        verify: None,
        slot_faces: 8192,
        max_distance: 50.0,
        orbit_yaw: 45.0,
        orbit_pitch: 35.0,
        orbit_zoom: 6.0,
        camera_player: false,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut next = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "--world" => o.world = PathBuf::from(next("--world")?),
            "--assets" => o.assets = Some(PathBuf::from(next("--assets")?)),
            "--sections" => {
                o.sections = next("--sections")?
                    .parse()
                    .map_err(|e| format!("--sections: {e}"))?;
                o.sections_explicit = true;
            }
            "--grid" => {
                o.grid = next("--grid")?
                    .parse()
                    .map_err(|e| format!("--grid: {e}"))?;
                o.grid_explicit = true;
            }
            "--layers" => {
                o.layers = next("--layers")?
                    .parse::<usize>()
                    .map_err(|e| format!("--layers: {e}"))?;
            }
            "--y-min" => {
                o.y_min = next("--y-min")?
                    .parse()
                    .map_err(|e| format!("--y-min: {e}"))?
            }
            "--y-max" => {
                o.y_max = next("--y-max")?
                    .parse()
                    .map_err(|e| format!("--y-max: {e}"))?
            }
            "--center-chunk" => {
                let s = next("--center-chunk")?;
                let (x, z) = s
                    .split_once(',')
                    .ok_or_else(|| "--center-chunk expects x,z".to_string())?;
                o.center_chunk = Some((
                    x.parse().map_err(|e| format!("--center-chunk x: {e}"))?,
                    z.parse().map_err(|e| format!("--center-chunk z: {e}"))?,
                ));
            }
            "--cpu-seconds" => {
                o.cpu_seconds = next("--cpu-seconds")?
                    .parse()
                    .map_err(|e| format!("--cpu-seconds: {e}"))?
            }
            "--gpu-seconds" => {
                o.gpu_seconds = next("--gpu-seconds")?
                    .parse()
                    .map_err(|e| format!("--gpu-seconds: {e}"))?
            }
            "--smoke" => {
                o.smoke = Some(
                    next("--smoke")?
                        .parse::<usize>()
                        .map_err(|e| format!("--smoke: {e}"))?
                        .max(1),
                )
            }
            "--classic" => o.classic = true,
            "--verify" => {
                o.verify = Some(
                    next("--verify")?
                        .parse::<usize>()
                        .map_err(|e| format!("--verify: {e}"))?
                        .max(1),
                )
            }
            "--slot-faces" => {
                o.slot_faces = next("--slot-faces")?
                    .parse()
                    .map_err(|e| format!("--slot-faces: {e}"))?
            }
            "--max-distance" => {
                o.max_distance = next("--max-distance")?
                    .parse()
                    .map_err(|e| format!("--max-distance: {e}"))?
            }
            "--yaw" => o.orbit_yaw = next("--yaw")?.parse().map_err(|e| format!("--yaw: {e}"))?,
            "--pitch" => {
                o.orbit_pitch = next("--pitch")?
                    .parse()
                    .map_err(|e| format!("--pitch: {e}"))?
            }
            "--zoom" => {
                o.orbit_zoom = next("--zoom")?
                    .parse()
                    .map_err(|e| format!("--zoom: {e}"))?
            }
            "--camera" => {
                let c = next("--camera")?;
                o.camera_player = match c.as_str() {
                    "player" => true,
                    "orbit" => false,
                    _ => return Err("--camera must be orbit|player".into()),
                };
            }
            "-h" | "--help" => {
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{}", usage())),
        }
        i += 1;
    }
    if o.sections == 0 && o.grid == 0 {
        return Err("--sections and --grid cannot both be zero".into());
    }
    // `--sections N` is a contiguous grid alias: use ceil(sqrt(N)) x
    // ceil(sqrt(N)) columns with neighbours available and the compact arena.
    if o.sections_explicit && !o.grid_explicit {
        let side = (o.sections as f64).sqrt().ceil() as usize;
        o.grid = side.max(1);
        o.layers = 0;
    }
    Ok(o)
}

fn main() -> Result<(), Box<dyn Error>> {
    let opts = parse_args()?;
    if let Some(n) = opts.verify {
        return gpu_driven::run_verify(
            &opts.world,
            opts.assets.as_deref(),
            opts.sections,
            opts.grid,
            opts.layers,
            opts.y_min,
            opts.y_max,
            opts.center_chunk,
            n,
        );
    }
    if !opts.classic {
        return gpu_driven::run(gpu_driven::Options {
            world: opts.world,
            assets: opts.assets,
            sections: opts.sections,
            grid: opts.grid,
            layers: opts.layers,
            y_min: opts.y_min,
            y_max: opts.y_max,
            center_chunk: opts.center_chunk,
            slot_faces: opts.slot_faces,
            max_distance: opts.max_distance,
            orbit_yaw: opts.orbit_yaw,
            orbit_pitch: opts.orbit_pitch,
            orbit_zoom: opts.orbit_zoom,
            player_camera: opts.camera_player,
            smoke: opts.smoke,
        });
    }
    let data = load_demo_data(&opts)?;
    println!(
        "demo terrain: {} sections from {}  data versions {:?}",
        data.sections.len(),
        data.world_name,
        data.data_versions
    );
    match opts.smoke {
        Some(frames) => run_smoke(&opts, &data, frames),
        None => run_window(opts, data),
    }
}

// ---------------------------------------------------------------------------
// Data selection
// ---------------------------------------------------------------------------

struct DemoData {
    world_name: String,
    data_versions: Vec<i32>,
    sections: Vec<SectionSource>,
    table: ModelTable,
}

fn load_demo_data(opts: &Opts) -> Result<DemoData, String> {
    let candidates = discover_region_dirs(&opts.world);
    let (region_dir, _, files) = candidates
        .first()
        .cloned()
        .ok_or_else(|| format!("no region directories under {}", opts.world.display()))?;
    println!(
        "using region dir {} ({} files)",
        region_dir.display(),
        files
    );

    let center = (0, 0);
    let radius: i32 = 12;
    let mut stems = Vec::new();
    let rmin = (-radius).div_euclid(32);
    let rmax = radius.div_euclid(32);
    for rx in rmin..=rmax {
        for rz in rmin..=rmax {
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
        println!("no terrain near chunk {center:?}; falling back to a sampled world load");
        loaded = load_world(&LoadOptions {
            region_dir: region_dir.clone(),
            region_filter: None,
            max_regions: None,
            target_sections: 20_000,
            center_chunk: None,
            chunk_radius: 0,
            keep_non_air: true,
        })?;
    }
    println!(
        "fastanvil: {}; parse errors: {}",
        loaded.fastanvil_note, loaded.parse_errors
    );
    let selected = select_sections(&loaded, opts.sections, center);
    if selected.is_empty() {
        return Err("no sections selected for the demo".into());
    }
    let sections: Vec<SectionSource> = selected
        .iter()
        .map(|&i| loaded.sections[i].clone())
        .collect();
    let table = build_model_table(&loaded.registry)?;
    Ok(DemoData {
        world_name: opts.world.display().to_string(),
        data_versions: loaded.data_versions,
        sections,
        table,
    })
}

// ---------------------------------------------------------------------------
// Meshing + stats
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct MeshStats {
    sections: usize,
    faces: usize,
    vertices: usize,
    millis: f64,
    sections_per_sec: f64,
    faces_per_sec: f64,
    overflow: usize,
}

impl MeshStats {
    fn new(
        sections: usize,
        faces: usize,
        vertices: usize,
        elapsed: Duration,
        overflow: usize,
    ) -> Self {
        let secs = elapsed.as_secs_f64().max(1e-9);
        Self {
            sections,
            faces,
            vertices,
            millis: elapsed.as_secs_f64() * 1000.0,
            sections_per_sec: sections as f64 / secs,
            faces_per_sec: faces as f64 / secs,
            overflow,
        }
    }
}

fn mesh_cpu_demo(data: &DemoData) -> (TerrainMesh, MeshStats) {
    let start = Instant::now();
    let inputs: Vec<SectionInput> = data.sections.iter().map(|s| s.to_input()).collect();
    let meshes: Vec<CpuMesh> = inputs.iter().map(|i| mesh_cpu(i, &data.table)).collect();
    let refs: Vec<SectionMeshRef<'_>> = data
        .sections
        .iter()
        .zip(meshes.iter())
        .map(|(s, m)| SectionMeshRef {
            source: s,
            vertices: &m.vertices,
            indices: &m.indices,
        })
        .collect();
    let terrain = build_terrain(&refs);
    let overflow = meshes.iter().filter(|m| m.overflow).count();
    let stats = MeshStats::new(
        terrain.sections,
        terrain.faces,
        terrain.vertices.len(),
        start.elapsed(),
        overflow,
    );
    (terrain, stats)
}

fn mesh_gpu_demo(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesher: &BatchMesher,
    data: &DemoData,
) -> Result<(TerrainMesh, MeshStats), String> {
    let start = Instant::now();
    let inputs: Vec<SectionInput> = data.sections.iter().map(|s| s.to_input()).collect();
    let mut meshes = Vec::with_capacity(inputs.len());
    for chunk in inputs.chunks(mesher.capacity) {
        let mut out = mesher.mesh(device, queue, chunk, &data.table)?;
        meshes.append(&mut out);
    }
    if meshes.len() != data.sections.len() {
        return Err(format!(
            "GPU returned {} meshes for {} sections",
            meshes.len(),
            data.sections.len()
        ));
    }
    let refs: Vec<SectionMeshRef<'_>> = data
        .sections
        .iter()
        .zip(meshes.iter())
        .map(|(s, m)| SectionMeshRef {
            source: s,
            vertices: &m.vertices,
            indices: &m.indices,
        })
        .collect();
    let terrain = build_terrain(&refs);
    let overflow = meshes.iter().filter(|m| m.overflow).count();
    let stats = MeshStats::new(
        terrain.sections,
        terrain.faces,
        terrain.vertices.len(),
        start.elapsed(),
        overflow,
    );
    Ok((terrain, stats))
}

// ---------------------------------------------------------------------------
// HUD
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct HudState {
    phase: String,
    phase_seconds: f64,
    last_mesh_ms: f64,
    cpu: Option<MeshStats>,
    gpu: Option<MeshStats>,
}

fn fmt_int(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out.chars().rev().collect()
}

fn draw_hud(ui: &mut egui::Ui, hud: &HudState) {
    let phase_color = if hud.phase.starts_with("GPU") {
        Color32::from_rgb(120, 220, 255)
    } else if hud.phase.starts_with("CPU") {
        Color32::from_rgb(255, 205, 110)
    } else {
        Color32::from_rgb(220, 220, 220)
    };
    egui::Frame::NONE
        .fill(Color32::from_black_alpha(190))
        .inner_margin(egui::Margin::same(18))
        .corner_radius(14.0)
        .show(ui, |ui| {
            ui.label(
                RichText::new(&hud.phase)
                    .size(54.0)
                    .strong()
                    .color(phase_color),
            );
            ui.label(
                RichText::new(format!(
                    "phase {:.1}s   |   last mesh {:.2} ms",
                    hud.phase_seconds, hud.last_mesh_ms
                ))
                .size(20.0)
                .color(Color32::from_gray(210)),
            );
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                stats_column(
                    ui,
                    "CPU",
                    hud.cpu.as_ref(),
                    Color32::from_rgb(255, 205, 110),
                );
                ui.add_space(54.0);
                stats_column(
                    ui,
                    "GPU",
                    hud.gpu.as_ref(),
                    Color32::from_rgb(120, 220, 255),
                );
            });
        });
}

fn stats_column(ui: &mut egui::Ui, name: &str, stats: Option<&MeshStats>, color: Color32) {
    ui.vertical(|ui| {
        ui.set_width(430.0);
        ui.label(RichText::new(name).size(30.0).strong().color(color));
        match stats {
            Some(s) => {
                ui.label(
                    RichText::new(format!("{} sections", fmt_int(s.sections)))
                        .size(26.0)
                        .color(Color32::WHITE),
                );
                ui.label(
                    RichText::new(format!("{} faces", fmt_int(s.faces)))
                        .size(26.0)
                        .color(Color32::WHITE),
                );
                ui.label(
                    RichText::new(format!("{:.2} ms total", s.millis))
                        .size(30.0)
                        .strong()
                        .color(color),
                );
                ui.label(
                    RichText::new(format!(
                        "{} sections/s",
                        fmt_int(s.sections_per_sec as usize)
                    ))
                    .size(24.0)
                    .color(Color32::from_gray(220)),
                );
                ui.label(
                    RichText::new(format!("{:.1} Mfaces/s", s.faces_per_sec / 1e6))
                        .size(24.0)
                        .color(Color32::from_gray(220)),
                );
                if s.overflow > 0 {
                    ui.label(
                        RichText::new(format!("OVERFLOW x{}", s.overflow))
                            .size(22.0)
                            .color(Color32::RED),
                    );
                }
            }
            None => {
                ui.label(
                    RichText::new("waiting...")
                        .size(26.0)
                        .color(Color32::from_gray(150)),
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Terrain rendering
// ---------------------------------------------------------------------------

const TERRAIN_SHADER: &str = r#"
struct Camera { view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> camera: Camera;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
};
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.position = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

struct TerrainRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    vertex_buf: Option<wgpu::Buffer>,
    index_buf: Option<wgpu::Buffer>,
    index_count: u32,
}

impl TerrainRenderer {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        use wgpu::util::DeviceExt;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(TERRAIN_SHADER)),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain camera layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain camera"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain camera bind group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RenderVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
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
                module: &module,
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
        Self {
            pipeline,
            bind_group,
            uniform_buf,
            vertex_buf: None,
            index_buf: None,
            index_count: 0,
        }
    }

    fn upload(&mut self, device: &wgpu::Device, terrain: &TerrainMesh) {
        use wgpu::util::DeviceExt;
        self.vertex_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain vertices"),
                contents: bytemuck::cast_slice(&terrain.vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            }),
        );
        self.index_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain indices"),
                contents: bytemuck::cast_slice(&terrain.indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            }),
        );
        self.index_count = terrain.indices.len() as u32;
    }

    fn render(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        width: u32,
        height: u32,
        angle: f32,
    ) {
        if self.index_count == 0 {
            return;
        }
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let eye = Vec3::new(angle.sin() * 7.0, 4.2, angle.cos() * 7.0);
        let view = Mat4::look_at_rh(eye, Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
        let proj = Mat4::perspective_rh(45f32.to_radians(), aspect, 0.05, 100.0);
        let view_proj = proj * view;
        queue.write_buffer(
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&CameraUniform {
                view_proj: view_proj.to_cols_array_2d(),
            }),
        );

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain pass"),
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
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        if let Some(vb) = &self.vertex_buf {
            pass.set_vertex_buffer(0, vb.slice(..));
        }
        if let Some(ib) = &self.index_buf {
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        }
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

fn create_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("terrain depth"),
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

// ---------------------------------------------------------------------------
// Windowed demo
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    CpuLabel,
    CpuShow,
    GpuLabel,
    GpuShow,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::CpuLabel => "CPU Meshing",
            Self::CpuShow => "CPU Result",
            Self::GpuLabel => "GPU Meshing",
            Self::GpuShow => "GPU Result",
        }
    }
}

struct DemoApp {
    opts: Opts,
    data: DemoData,
    window: Option<DemoWindow>,
}

struct DemoWindow {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    terrain: TerrainRenderer,
    depth: wgpu::TextureView,
    data: DemoData,
    gpu_mesher: BatchMesher,
    phase: Phase,
    phase_start: Instant,
    last_frame: Instant,
    angle: f32,
    cpu_stats: Option<MeshStats>,
    gpu_stats: Option<MeshStats>,
    last_mesh_ms: f64,
    opts: Opts,
}

impl DemoWindow {
    fn new(opts: Opts, data: DemoData, window: Arc<Window>) -> Result<Self, Box<dyn Error>> {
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
        let info = adapter.get_info();
        println!(
            "adapter: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("gpu-meshing demo"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            }))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("surface has no default configuration")?;
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);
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
        let terrain = TerrainRenderer::new(&device, config.format);
        let capacity = data.sections.len().clamp(1, 128);
        let gpu_mesher = BatchMesher::new(&device, capacity)?;
        warm_up_gpu(&device, &queue, &gpu_mesher, &data)?;
        let now = Instant::now();
        println!(
            "demo window ready: {}x{}, batch capacity {}",
            config.width, config.height, capacity
        );
        Ok(Self {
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
            data,
            gpu_mesher,
            phase: Phase::CpuLabel,
            phase_start: now,
            last_frame: now,
            angle: 0.0,
            cpu_stats: None,
            gpu_stats: None,
            last_mesh_ms: 0.0,
            opts,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth = create_depth(&self.device, width, height);
    }

    fn update_phase(&mut self) -> Result<(), Box<dyn Error>> {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame);
        self.last_frame = now;
        if matches!(self.phase, Phase::CpuShow | Phase::GpuShow) {
            self.angle += dt.as_secs_f32() * 0.55;
        }
        let elapsed = now.duration_since(self.phase_start).as_secs_f64();
        let duration = match self.phase {
            Phase::CpuLabel | Phase::GpuLabel => 2.0,
            Phase::CpuShow => self.opts.cpu_seconds.max(0.2),
            Phase::GpuShow => self.opts.gpu_seconds.max(0.2),
        };
        if elapsed < duration {
            return Ok(());
        }
        match self.phase {
            Phase::CpuLabel => {
                println!(
                    "\n=== CPU meshing {} sections ===",
                    self.data.sections.len()
                );
                let (terrain, stats) = mesh_cpu_demo(&self.data);
                self.terrain.upload(&self.device, &terrain);
                print_stats("CPU", &stats);
                self.cpu_stats = Some(stats.clone());
                self.last_mesh_ms = stats.millis;
                self.phase = Phase::CpuShow;
            }
            Phase::CpuShow => {
                self.phase = Phase::GpuLabel;
            }
            Phase::GpuLabel => {
                println!(
                    "\n=== GPU meshing {} sections ===",
                    self.data.sections.len()
                );
                let (terrain, stats) =
                    mesh_gpu_demo(&self.device, &self.queue, &self.gpu_mesher, &self.data)?;
                self.terrain.upload(&self.device, &terrain);
                print_stats("GPU", &stats);
                self.gpu_stats = Some(stats.clone());
                self.last_mesh_ms = stats.millis;
                self.phase = Phase::GpuShow;
            }
            Phase::GpuShow => {
                self.phase = Phase::CpuLabel;
            }
        }
        self.phase_start = now;
        Ok(())
    }

    fn hud(&self) -> HudState {
        HudState {
            phase: self.phase.label().to_string(),
            phase_seconds: self.phase_start.elapsed().as_secs_f64(),
            last_mesh_ms: self.last_mesh_ms,
            cpu: self.cpu_stats.clone(),
            gpu: self.gpu_stats.clone(),
        }
    }

    fn render(&mut self) -> Result<(), Box<dyn Error>> {
        self.update_phase()?;

        let raw = self.egui_state.take_egui_input(&self.window);
        let hud = self.hud();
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
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err("surface validation error".into());
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("demo frame"),
            });
        let user_cmds = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        self.terrain.render(
            &self.queue,
            &mut encoder,
            &view,
            &self.depth,
            self.config.width,
            self.config.height,
            self.angle,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
        self.queue.present(frame);
        for id in &textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        self.window.request_redraw();
        Ok(())
    }
}

fn print_stats(label: &str, stats: &MeshStats) {
    println!(
        "{label}: {} sections, {} faces, {} vertices, {:.2} ms -> {:.0} sections/s, {:.1} Mfaces/s (overflow {})",
        stats.sections,
        stats.faces,
        stats.vertices,
        stats.millis,
        stats.sections_per_sec,
        stats.faces_per_sec / 1e6,
        stats.overflow
    );
}

impl ApplicationHandler for DemoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("gpu-meshing: CPU vs GPU section meshing")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        match DemoWindow::new(self.opts.clone(), self.data.clone(), window) {
            Ok(w) => self.window = Some(w),
            Err(e) => {
                eprintln!("failed to initialize demo: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(w) = self.window.as_mut() else {
            return;
        };
        let _ = w.egui_state.on_window_event(&w.window, &event);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => w.resize(size.width, size.height),
            WindowEvent::ScaleFactorChanged { .. } => {
                let size = w.window.inner_size();
                w.resize(size.width, size.height);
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
            WindowEvent::RedrawRequested => {
                if let Err(e) = w.render() {
                    eprintln!("demo render error: {e}");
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

fn run_window(opts: Opts, data: DemoData) -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = DemoApp {
        opts,
        data,
        window: None,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}

// Needed for data clone in `resumed`; ModelTable is Copy and sections are small.
impl Clone for DemoData {
    fn clone(&self) -> Self {
        Self {
            world_name: self.world_name.clone(),
            data_versions: self.data_versions.clone(),
            sections: self.sections.clone(),
            table: self.table.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Headless smoke
// ---------------------------------------------------------------------------

fn warm_up_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesher: &BatchMesher,
    data: &DemoData,
) -> Result<(), String> {
    let inputs: Vec<SectionInput> = data
        .sections
        .iter()
        .take(mesher.capacity)
        .map(|s| s.to_input())
        .collect();
    if !inputs.is_empty() {
        let _ = mesher.mesh(device, queue, &inputs, &data.table)?;
    }
    Ok(())
}

fn run_smoke(_opts: &Opts, data: &DemoData, frames: usize) -> Result<(), Box<dyn Error>> {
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
    let info = adapter.get_info();
    println!(
        "smoke adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-meshing demo smoke"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))?;

    let mesher = BatchMesher::new(&device, data.sections.len().clamp(1, 128))?;
    let _ = mesh_cpu_demo(data); // warm allocator
    warm_up_gpu(&device, &queue, &mesher, data)?; // compile Metal pipeline
    println!("\n=== smoke CPU meshing ===");
    let (_cpu_terrain, cpu_stats) = mesh_cpu_demo(data);
    print_stats("CPU", &cpu_stats);
    println!("\n=== smoke GPU meshing ===");
    let (gpu_terrain, gpu_stats) = mesh_gpu_demo(&device, &queue, &mesher, data)?;
    print_stats("GPU", &gpu_stats);

    let width = 1280u32;
    let height = 720u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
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
    let mut terrain = TerrainRenderer::new(&device, format);
    terrain.upload(&device, &gpu_terrain);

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

    let mut angle = 0.0f32;
    for frame_index in 0..frames {
        const PHASE: &str = "GPU Result";
        let hud = HudState {
            phase: PHASE.into(),
            phase_seconds: (frame_index + 1) as f64 / 60.0,
            last_mesh_ms: gpu_stats.millis,
            cpu: Some(cpu_stats.clone()),
            gpu: Some(gpu_stats.clone()),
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
        let paint_jobs = egui_ctx.tessellate(shapes, pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smoke frame"),
        });
        let user_cmds =
            egui_renderer.update_buffers(&device, &queue, &mut encoder, &paint_jobs, &screen);
        terrain.render(
            &queue,
            &mut encoder,
            &color_view,
            &depth,
            width,
            height,
            angle,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smoke egui pass"),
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
            egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        if frame_index + 1 == frames {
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
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        for id in &textures_delta.free {
            egui_renderer.free_texture(id);
        }
        angle += 0.09;
    }

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()?.expect("readback map failed");
    let data = slice.get_mapped_range()?;
    let mut non_bg = 0usize;
    let mut bright = 0usize;
    let mut min = 255u8;
    let mut max = 0u8;
    let bg = [data[0], data[1], data[2]];
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height as usize {
        for x in 0..width as usize {
            let i = y * bytes_per_row as usize + x * 4;
            let (r, g, b) = (data[i], data[i + 1], data[i + 2]);
            let mx = r.max(g).max(b);
            min = min.min(mx);
            max = max.max(mx);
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
    let _ = std::fs::write("target/demo_smoke.ppm", &ppm);
    println!("smoke image: target/demo_smoke.ppm");
    drop(data);
    readback.unmap();
    println!(
        "smoke render: {frames} frames, {non_bg} non-background px, {bright} bright/text px, luma range {min}..{max}"
    );
    if non_bg < 20_000 || bright < 100 {
        return Err(format!("smoke render looks empty (non_bg={non_bg}, bright={bright})").into());
    }
    println!(
        "SMOKE PASS: CPU {:.2} ms, GPU {:.2} ms, {} vs {} faces",
        cpu_stats.millis, gpu_stats.millis, cpu_stats.faces, gpu_stats.faces
    );
    Ok(())
}
