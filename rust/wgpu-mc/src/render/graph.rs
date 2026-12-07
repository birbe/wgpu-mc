use glam::{IVec3, Mat4, ivec3};
use linked_hash_map::LinkedHashMap;
use std::collections::HashMap;
use std::sync::Arc;
use treeculler::{AABB, BVol, Frustum, Vec3};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use wgpu::{
    BufferUsages, Color, IndexFormat, LoadOp, Operations, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, SamplerBindingType, ShaderStages,
    StoreOp,
};

use crate::WmRenderer;
use crate::mc::Scene;
use crate::mc::entity::InstanceVertex;
use crate::mc::resource::ResourcePath;
use crate::render::entity::EntityVertex;
use crate::render::mesh::MeshShaderRenderer;
use crate::render::pipeline::{BLOCK_TEXTURES, QuadVertex};
use crate::render::shader::WgslShader;
use crate::render::shaderpack::{
    BindGroupDef, LonghandResourceConfig, PipelineConfig, ShaderPackConfig,
    ShorthandResourceConfig, TypeResourceConfig,
};
use crate::render::sky::{SkyVertex, SunMoonVertex};
use crate::texture::TextureAndView;

/// Camera matrices uploaded by the host every frame. They are used to build a
/// frustum for the in-game terrain draw, which otherwise has to submit every
/// loaded section.
static CAMERA_PROJECTION: parking_lot::Mutex<Option<[f32; 16]>> = parking_lot::Mutex::new(None);
static CAMERA_VIEW: parking_lot::Mutex<Option<[f32; 16]>> = parking_lot::Mutex::new(None);

/// Translate a WGSL fragment entry point to MSL for the passthrough Metal
/// pipeline. The mesh stage is passthrough MSL as well, so wgpu cannot reflect
/// either stage's interface; this deliberately skips full validation.
#[cfg(target_os = "macos")]
fn wgsl_fragment_to_msl(source: &str, entry: &str) -> Option<String> {
    let module = naga::front::wgsl::parse_str(source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::empty(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()?;

    // wgpu-hal counts native resource slots per shader stage. Group 0 is the
    // task/mesh intrinsics layout (not visible to the fragment stage), so the
    // fragment's own group 1 bindings start at native slot 0.
    let mut resources = naga::back::msl::BindingMap::default();
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 0,
        },
        naga::back::msl::BindTarget {
            texture: Some(0),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 1,
        },
        naga::back::msl::BindTarget {
            sampler: Some(naga::back::msl::BindSamplerTarget::Resource(0)),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 2,
        },
        naga::back::msl::BindTarget {
            texture: Some(1),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 3,
        },
        naga::back::msl::BindTarget {
            sampler: Some(naga::back::msl::BindSamplerTarget::Resource(1)),
            ..Default::default()
        },
    );
    let mut per_entry = naga::back::msl::EntryPointResourceMap::default();
    per_entry.insert(
        entry.to_string(),
        naga::back::msl::EntryPointResources {
            resources,
            ..Default::default()
        },
    );
    let options = naga::back::msl::Options {
        per_entry_point_map: per_entry,
        ..Default::default()
    };
    let pipeline_options = naga::back::msl::PipelineOptions {
        entry_point: Some((naga::ShaderStage::Fragment, entry.to_string())),
        ..Default::default()
    };
    let (msl, _) =
        naga::back::msl::write_string(&module, &info, &options, &pipeline_options).ok()?;

    // Slang emits TEXCOORD/TEXCOORD_n for the mesh varyings; naga emits
    // user(locN) for fragment inputs. Align the names so Metal links them.
    Some(
        msl.replace("user(loc0)", "user(TEXCOORD)")
            .replace("user(loc1)", "user(TEXCOORD_1)")
            .replace("user(loc2)", "user(TEXCOORD_2)")
            .replace("user(loc3)", "user(TEXCOORD_3)")
            .replace("user(loc4)", "user(TEXCOORD_4)")
            .replace("user(loc5)", "user(TEXCOORD_5)")
            .replace("user(loc6)", "user(TEXCOORD_6)")
            .replace("user(loc7)", "user(TEXCOORD_7)"),
    )
}

/// Translate a WGSL fragment entry point to SPIR-V for the passthrough Vulkan
/// pipeline. Like the MSL path, the mesh stage is passthrough, so wgpu cannot
/// cross-validate the interface; this deliberately skips full validation.
#[cfg(not(target_os = "macos"))]
fn wgsl_fragment_to_spirv(source: &str, entry: &str) -> Option<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::empty(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()?;

    let mut options = naga::back::spv::Options::default();
    options.fake_missing_bindings = false;
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: entry.to_string(),
    };
    naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options)).ok()
}

/// `id` matches the host's matrix ids: 0 = projection, 2 = view.
pub fn set_camera_matrix(id: u32, matrix: [f32; 16]) {
    match id {
        0 => *CAMERA_PROJECTION.lock() = Some(matrix),
        2 => *CAMERA_VIEW.lock() = Some(matrix),
        _ => {}
    }
}

/// Camera position in the terrain shader's frame (origin at the camera
/// section's corner, absolute Y), derived from the uploaded view matrix.
pub fn camera_world_position() -> Option<[f32; 3]> {
    let view = (*CAMERA_VIEW.lock())?;
    let inverse = glam::Mat4::from_cols_array(&view).inverse();
    let position = inverse.w_axis;
    Some([position.x, position.y, position.z])
}

/// Camera projection * view, in the same reversed-Z clip convention the
/// terrain pipelines use.
pub fn camera_view_projection() -> Option<Mat4> {
    let projection = *CAMERA_PROJECTION.lock();
    let view = *CAMERA_VIEW.lock();
    Some(Mat4::from_cols_array(&projection?) * Mat4::from_cols_array(&view?))
}

struct CameraPlanes {
    /// Left, right, bottom, top, near. The far plane is omitted because
    /// Minecraft uses an infinite projection; the scene radius bounds it.
    planes: [[f32; 4]; 5],
}

fn camera_planes() -> Option<CameraPlanes> {
    let projection = *CAMERA_PROJECTION.lock();
    let view = *CAMERA_VIEW.lock();
    let (projection, view) = (projection?, view?);
    let mvp = glam::Mat4::from_cols_array(&projection) * glam::Mat4::from_cols_array(&view);
    let row = |index: usize| mvp.row(index).to_array();
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let row0 = row(0);
    let row1 = row(1);
    let row2 = row(2);
    let row3 = row(3);
    Some(CameraPlanes {
        // x in [-w, w]
        planes: [
            add(row3, row0),
            sub(row3, row0),
            // y in [-w, w]
            add(row3, row1),
            sub(row3, row1),
            // WGPU clip space: z in [0, w]
            row2,
        ],
    })
}

fn aabb_visible(planes: &CameraPlanes, min: [f32; 3], max: [f32; 3]) -> bool {
    for plane in &planes.planes {
        let x = if plane[0] >= 0.0 { max[0] } else { min[0] };
        let y = if plane[1] >= 0.0 { max[1] } else { min[1] };
        let z = if plane[2] >= 0.0 { max[2] } else { min[2] };
        if plane[0] * x + plane[1] * y + plane[2] * z + plane[3] < 0.0 {
            return false;
        }
    }
    true
}

fn fallback_graph_texture(gpu: &crate::Gpu, src: &str, label: &str) -> TextureAndView {
    let size = 32u32;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let is_moon = src.contains("moon");
    let color = if is_moon {
        [220, 230, 255]
    } else {
        [255, 240, 150]
    };
    let center = (size as f32 - 1.0) * 0.5;
    let radius = size as f32 * 0.45;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            if dx * dx + dy * dy > radius * radius {
                continue;
            }
            let index = ((y * size + x) * 4) as usize;
            pixels[index..index + 4].copy_from_slice(&[color[0], color[1], color[2], 255]);
        }
    }
    TextureAndView::from_rgb_bytes(
        gpu,
        &pixels,
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        Some(label),
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .expect("failed to create fallback graph texture")
}

pub trait Geometry: Send + Sync {
    fn render<'graph: 'pass, 'pass>(
        &mut self,
        wm: &WmRenderer,
        render_graph: &'graph RenderGraph,
        bound_pipeline: &'graph BoundPipeline,
        render_pass: &mut wgpu::RenderPass<'pass>,
    );
}

#[derive(Debug)]
pub enum ResourceBacking {
    Buffer(Arc<wgpu::Buffer>, wgpu::BufferBindingType),
    BufferArray(Vec<Arc<wgpu::Buffer>>),
    Texture2D(Arc<TextureAndView>),
    Sampler(Arc<wgpu::Sampler>),
}

impl ResourceBacking {
    pub fn get_bind_group_layout_entry(&self, binding: u32) -> wgpu::BindGroupLayoutEntry {
        match self {
            ResourceBacking::Buffer(_, buffer_ty) => wgpu::BindGroupLayoutEntry {
                binding,
                // Graph buffers are used by the vertex/fragment pipelines. Do
                // not use `all()`: in wgpu 31 that includes the ray-tracing
                // stages, which requires a feature we do not enable.
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: *buffer_ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ResourceBacking::BufferArray(_buffers) => wgpu::BindGroupLayoutEntry {
                binding,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ResourceBacking::Texture2D(texture) => wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    // R32Float (the Hi-Z chain) is not filterable; the debug
                    // overlay uses textureLoad, so mark it accordingly.
                    sample_type: wgpu::TextureSampleType::Float {
                        filterable: !matches!(
                            texture.format,
                            wgpu::TextureFormat::R32Float
                                | wgpu::TextureFormat::Rgba32Float
                                | wgpu::TextureFormat::Depth32Float
                        ),
                    },
                    view_dimension: texture.view_dimension,
                    multisampled: false,
                },
                count: None,
            },
            ResourceBacking::Sampler(_) => wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        }
    }

    pub fn get_bind_group_entries(&self, index: u32) -> Vec<wgpu::BindGroupEntry> {
        match self {
            ResourceBacking::Buffer(buffer, _buffer_ty) => vec![wgpu::BindGroupEntry {
                binding: index,
                resource: wgpu::BindingResource::Buffer(buffer.as_entire_buffer_binding()),
            }],
            ResourceBacking::Texture2D(texture) => vec![wgpu::BindGroupEntry {
                binding: index,
                resource: wgpu::BindingResource::TextureView(&texture.view),
            }],
            ResourceBacking::Sampler(sampler) => vec![wgpu::BindGroupEntry {
                binding: index,
                resource: wgpu::BindingResource::Sampler(sampler),
            }],
            // RenderResource::TextureHandle(handle) => vec![
            //     wgpu::BindGroupEntry {
            //         binding: index,
            //         resource: wgpu::BindingResource::TextureView(handle.),
            //     }
            // ],
            _ => todo!(),
        }
    }
}

#[derive(Debug)]
pub enum WmBindGroup {
    Resource(String),
    Custom(wgpu::BindGroup),
}

#[derive(Debug)]
pub struct BoundPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub bind_groups: Vec<(u32, WmBindGroup)>,
    pub config: PipelineConfig,
    _bind_group_layouts: Vec<wgpu::BindGroupLayout>,
}

#[derive(Debug)]
pub struct RenderGraph {
    pub config: ShaderPackConfig,
    pub pipelines: LinkedHashMap<String, BoundPipeline>,
    pub resources: HashMap<String, ResourceBacking>,
    /// Colour format of the pass the graph renders into.
    pub color_format: wgpu::TextureFormat,
    /// Depth format of the pass the graph renders into.
    pub depth_format: wgpu::TextureFormat,
    /// Front face winding of the geometry the graph renders.
    pub front_face: wgpu::FrontFace,
    /// Depth comparison for the pass the graph renders into. Minecraft's main
    /// pass is reversed-Z (clear 0.0, compare GREATER_EQUAL); a conventional
    /// pass is LESS_EQUAL against a 1.0 clear.
    pub depth_compare: wgpu::CompareFunction,
}

impl RenderGraph {
    fn create_pipelines(
        &mut self,
        wm: &WmRenderer,
        custom_bind_groups: Option<HashMap<String, &wgpu::BindGroupLayout>>,
        geometry_vertex_layouts: Option<HashMap<String, Vec<wgpu::VertexBufferLayout>>>,
    ) {
        self.pipelines.clear();

        'pipelines: for (pipeline_name, pipeline_config) in &self.config.pipelines.pipelines {
            let mut owned_bind_group_layouts: Vec<wgpu::BindGroupLayout> = Vec::new();
            for (_slot, def) in &pipeline_config.bind_groups {
                if let BindGroupDef::Entries(entries) = def {
                    let Some(layout_entries) = entries
                        .iter()
                        .map(|(index, resource_id)| {
                            self.resources.get(resource_id).map(|resource| {
                                resource.get_bind_group_layout_entry(*index as u32)
                            })
                        })
                        .collect::<Option<Vec<wgpu::BindGroupLayoutEntry>>>()
                    else {
                        log::warn!(
                            "skipping pipeline {pipeline_name}: a bind group resource is missing"
                        );
                        continue 'pipelines;
                    };
                    owned_bind_group_layouts.push(wm.gpu.device.create_bind_group_layout(
                        &wgpu::BindGroupLayoutDescriptor {
                            label: None,
                            entries: &layout_entries,
                        },
                    ));
                }
            }

            let mut owned_layouts_iter = owned_bind_group_layouts.iter();
            let max_slot = pipeline_config
                .bind_groups
                .keys()
                .copied()
                .max()
                .unwrap_or(0) as usize;
            let mut bind_group_layouts: Vec<Option<&wgpu::BindGroupLayout>> =
                vec![None; max_slot + 1];
            for (slot, def) in &pipeline_config.bind_groups {
                let layout = match def {
                    BindGroupDef::Entries(_) => owned_layouts_iter.next().unwrap(),
                    BindGroupDef::Resource(resource) => match (&resource[..], &custom_bind_groups) {
                        ("@bg_ssbo_chunks", _) => wm.bind_group_layouts.get("ssbo").unwrap(),
                        ("@bg_translucent", _) => {
                            wm.bind_group_layouts.get("ssbo_translucent").unwrap()
                        }
                        ("@bg_entity", _) => wm.bind_group_layouts.get("entity").unwrap(),
                        (_, Some(custom)) => {
                            if let Some(entry) = custom.get(resource) {
                                entry
                            } else {
                                unimplemented!("{}", resource)
                            }
                        }
                        (_, None) => unimplemented!(),
                    },
                };
                bind_group_layouts[*slot as usize] = Some(layout);
            }

            let wm_bind_groups = pipeline_config
                .bind_groups
                .iter()
                .map(|(slot, def)| match def {
                    BindGroupDef::Entries(entries) => {
                        let entries = entries
                            .iter()
                            .flat_map(|(index, resource_id)| {
                                let resource = self.resources.get(resource_id).unwrap();
                                resource.get_bind_group_entries(*index as u32)
                            })
                            .collect::<Vec<wgpu::BindGroupEntry>>();

                        let bind_group =
                            wm.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: bind_group_layouts[*slot as usize].as_ref().unwrap(),
                                entries: &entries,
                            });

                        (*slot as u32, WmBindGroup::Custom(bind_group))
                    }
                    BindGroupDef::Resource(resource) => {
                        (*slot as u32, WmBindGroup::Resource(resource.clone()))
                    }
                })
                .collect::<Vec<(u32, WmBindGroup)>>();

            let immediate_size: u32 = pipeline_config
                .immediates
                .iter()
                .map(|(_index, name)| match &name[..] {
                    "@pc_mat4_model" => 64,
                    "@pc_section_position" => 12,
                    "@pc_total_sections" => 4,
                    "@pc_parts_per_entity" => 4,
                    "@pc_electrum_color" => 16,
                    "@pc_environment_data" => 68,
                    _ => unimplemented!(),
                })
                .sum();

            let layout = wm
                .gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &bind_group_layouts,
                    immediate_size,
                });

            // Shader loading. A pipeline with `mesh_shader` set is created as
            // a mesh-shader pipeline: the mesh (and optionally task) stages
            // come from that module and no vertex buffers are bound. Ordinary
            // pipelines load a WGSL module named by `vertex_shader` /
            // `frag_shader` (falling back to the pipeline name) with `vert`
            // and `frag` entry points.
            let label = pipeline_name.to_string();

            let primitive = wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: self.front_face,
                cull_mode: if std::env::var_os("WGPU_MC_NO_CULL").is_some() {
                    None
                } else {
                    Some(wgpu::Face::Back)
                },
                unclipped_depth: false,
                polygon_mode: Default::default(),
                conservative: false,
            };

            let depth_stencil = pipeline_config.depth.as_ref().map(|_| {
                // Diagnostic: keep the depth attachment but make the
                // engine terrain ignore it, without disabling depth
                // for Minecraft's own pipelines.
                let engine_no_depth = std::env::var_os("WGPU_MC_ENGINE_NO_DEPTH").is_some();
                let sky_overlay = matches!(
                    pipeline_config.geometry.as_str(),
                    "@geo_sky_scatter" | "@geo_sky_fog" | "@geo_sun_moon"
                ) || pipeline_name.starts_with("debug_");
                wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(!engine_no_depth && pipeline_config.depth_write),
                    // Terrain models contain coplanar overlay faces
                    // (e.g. grass_block_side_overlay). They must pass
                    // the depth test after the base face writes, so
                    // compare with or-equal. The direction comes from
                    // the target pass (reversed-Z in Minecraft).
                    depth_compare: Some(if engine_no_depth || sky_overlay {
                        wgpu::CompareFunction::Always
                    } else {
                        self.depth_compare
                    }),
                    stencil: wgpu::StencilState::default(),
                    bias: Default::default(),
                }
            });

            let fragment_targets: Vec<Option<wgpu::ColorTargetState>> = pipeline_config
                .output
                .iter()
                .map(|_| {
                    Some(wgpu::ColorTargetState {
                        format: self.color_format,
                        blend: Some(match &pipeline_config.blending[..] {
                            "alpha_blending" => wgpu::BlendState::ALPHA_BLENDING,
                            "premultiplied_alpha_blending" => {
                                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
                            }
                            "replace" => wgpu::BlendState::REPLACE,
                            "color_add_alpha_blending" => wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::Zero,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            },
                            _ => unimplemented!("Unknown blend state"),
                        }),
                        write_mask: Default::default(),
                    })
                })
                .collect();

            let render_pipeline = if let Some(mesh_shader_name) =
                pipeline_config.mesh_shader.as_deref()
            {
                // Mesh pipelines run slang shaders: build.rs compiles
                // shaders/<name>.slang to shaders/gen/<name>.msl and exports
                // the path as WGPUMC_SLANG_MSL_<STEM>. The raw MSL is passed
                // straight through to the Metal backend; there is no WGSL
                // fallback. The colour fragment stage stays in WGSL and is
                // loaded separately below.
                // The path is baked in at compile time by build.rs; build-script
                // env vars are invisible to std::env::var at runtime.
                #[cfg(target_os = "macos")]
                let module = {
                    let msl_path: Option<&str> = match mesh_shader_name {
                        "depth_prepass" => Some(env!("WGPUMC_SLANG_MSL_DEPTH_PREPASS")),
                        "occlusion" => Some(env!("WGPUMC_SLANG_MSL_OCCLUSION")),
                        _ => None,
                    };
                    let Some(msl) =
                        msl_path.and_then(|path| std::fs::read_to_string(path).ok())
                    else {
                        log::error!(
                            "no slang MSL found for mesh shader {mesh_shader_name}; \
                             was slangc available when building?"
                        );
                        continue;
                    };

                    // SAFETY: the MSL is produced by our own build script from
                    // the slang sources in shaders/ and is never user-supplied.
                    unsafe {
                        wm.gpu
                            .device
                            .create_shader_module_passthrough(
                                wgpu::ShaderModuleDescriptorPassthrough {
                                    label: Some(&label),
                                    entry_points: std::borrow::Cow::Owned(vec![
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "taskMain".into(),
                                            workgroup_size: (1, 1, 1),
                                        },
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "meshMain".into(),
                                            // section_common.MESH_THREADS_PER_WORKGROUP
                                            workgroup_size: (32, 1, 1),
                                        },
                                    ]),
                                    msl: Some(msl.into()),
                                    ..Default::default()
                                },
                            )
                    }
                };

                #[cfg(not(target_os = "macos"))]
                let module = {
                    let spirv_path: Option<&str> = match mesh_shader_name {
                        "depth_prepass" => Some(env!("WGPUMC_SLANG_SPV_DEPTH_PREPASS")),
                        "occlusion" => Some(env!("WGPUMC_SLANG_SPV_OCCLUSION")),
                        _ => None,
                    };
                    let Some(bytes) = spirv_path.and_then(|path| std::fs::read(path).ok()) else {
                        log::error!(
                            "no slang SPIR-V found for mesh shader {mesh_shader_name}; \
                             was slangc available when building?"
                        );
                        continue;
                    };
                    if bytes.len() % 4 != 0 {
                        log::error!(
                            "slang SPIR-V for mesh shader {mesh_shader_name} has an invalid length"
                        );
                        continue;
                    }
                    let spirv: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                        .collect();

                    // SAFETY: the SPIR-V is produced by our own build script
                    // from the slang sources in shaders/ and is never
                    // user-supplied.
                    unsafe {
                        wm.gpu
                            .device
                            .create_shader_module_passthrough(
                                wgpu::ShaderModuleDescriptorPassthrough {
                                    label: Some(&label),
                                    entry_points: std::borrow::Cow::Owned(vec![
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "taskMain".into(),
                                            workgroup_size: (1, 1, 1),
                                        },
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "meshMain".into(),
                                            // section_common.MESH_THREADS_PER_WORKGROUP
                                            workgroup_size: (32, 1, 1),
                                        },
                                    ]),
                                    spirv: Some(std::borrow::Cow::Owned(spirv)),
                                    ..Default::default()
                                },
                            )
                    }
                };

                // Mesh pipelines reserve group 0 for the engine's
                // @bg_mesh_intrinsics bind group (TaskInput + Hi-Z). Fragment
                // bind groups are declared by the pipeline config starting at
                // group 1.
                if bind_group_layouts.first().and_then(|layout| *layout).is_some() {
                    log::error!(
                        "mesh pipeline {pipeline_name}: bind group 0 is reserved for @bg_mesh_intrinsics"
                    );
                    continue;
                }

                // The fragment stage is authored in WGSL and compiled to the
                // platform's passthrough form. Both stages are passthrough, so
                // wgpu does not try to cross-validate their interfaces (the
                // mesh stage exposes none).
                #[cfg(target_os = "macos")]
                let fragment_module = if pipeline_config.output.is_empty() {
                    None
                } else {
                    let frag_name = pipeline_config
                        .frag_shader
                        .as_deref()
                        .unwrap_or("terrain_viewer");
                    let path = ResourcePath(format!("wgpu_mc:shaders/{frag_name}.wgsl"));
                    let Some(source) = wm.mc.resource_provider.get_bytes(&path) else {
                        log::error!(
                            "failed to load fragment shader for mesh pipeline {pipeline_name}"
                        );
                        continue;
                    };
                    let Ok(source) = std::str::from_utf8(&source) else {
                        log::error!(
                            "fragment shader for mesh pipeline {pipeline_name} is not UTF-8"
                        );
                        continue;
                    };
                    let Some(msl) = wgsl_fragment_to_msl(source, "frag") else {
                        log::error!(
                            "failed to compile fragment shader for mesh pipeline {pipeline_name}"
                        );
                        continue;
                    };
                    // SAFETY: the MSL is generated by naga from our own WGSL
                    // shader and is never user-supplied.
                    Some(unsafe {
                        wm.gpu
                            .device
                            .create_shader_module_passthrough(
                                wgpu::ShaderModuleDescriptorPassthrough {
                                    label: Some(&label),
                                    entry_points: std::borrow::Cow::Owned(vec![
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "frag".into(),
                                            workgroup_size: (0, 0, 0),
                                        },
                                    ]),
                                    msl: Some(msl.into()),
                                    ..Default::default()
                                },
                            )
                    })
                };
                #[cfg(not(target_os = "macos"))]
                let fragment_module = if pipeline_config.output.is_empty() {
                    None
                } else {
                    let frag_name = pipeline_config
                        .frag_shader
                        .as_deref()
                        .unwrap_or("terrain_viewer");
                    let path = ResourcePath(format!("wgpu_mc:shaders/{frag_name}.wgsl"));
                    let Some(source) = wm.mc.resource_provider.get_bytes(&path) else {
                        log::error!(
                            "failed to load fragment shader for mesh pipeline {pipeline_name}"
                        );
                        continue;
                    };
                    let Ok(source) = std::str::from_utf8(&source) else {
                        log::error!(
                            "fragment shader for mesh pipeline {pipeline_name} is not UTF-8"
                        );
                        continue;
                    };
                    let Some(spirv) = wgsl_fragment_to_spirv(source, "frag") else {
                        log::error!(
                            "failed to compile fragment shader for mesh pipeline {pipeline_name}"
                        );
                        continue;
                    };
                    // SAFETY: the SPIR-V is generated by naga from our own WGSL
                    // shader and is never user-supplied.
                    Some(unsafe {
                        wm.gpu
                            .device
                            .create_shader_module_passthrough(
                                wgpu::ShaderModuleDescriptorPassthrough {
                                    label: Some(&label),
                                    entry_points: std::borrow::Cow::Owned(vec![
                                        wgpu::PassthroughShaderEntryPoint {
                                            name: "frag".into(),
                                            workgroup_size: (0, 0, 0),
                                        },
                                    ]),
                                    spirv: Some(std::borrow::Cow::Owned(spirv)),
                                    ..Default::default()
                                },
                            )
                    })
                };
                let fragment = fragment_module
                    .as_ref()
                    .map(|module| wgpu::FragmentState {
                        module,
                        entry_point: Some("frag"),
                        compilation_options: Default::default(),
                        targets: &fragment_targets,
                    });

                // Group 0 is the mesh intrinsics layout; the yaml bind groups
                // follow at their declared slots (starting at 1).
                let task_layout =
                    crate::render::mesh::task_shader_bind_group_layout(&wm.gpu.device);
                let mut mesh_layouts: Vec<Option<&wgpu::BindGroupLayout>> =
                    Vec::with_capacity(bind_group_layouts.len() + 1);
                mesh_layouts.push(Some(&task_layout));
                mesh_layouts.extend_from_slice(&bind_group_layouts[1..]);
                let layout = wm.gpu.device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: Some("mesh intrinsics + fragment layout"),
                        bind_group_layouts: &mesh_layouts,
                        immediate_size: 0,
                    },
                );

                // Task+mesh: the task shader culls per section and
                // DispatchMeshes the section's quad groups. (The user's Xcode
                // GPU trace confirmed this path dispatches and rasterizes on
                // Metal; the payload-free mesh-only variant never executes.)
                let task = Some(wgpu::TaskState {
                    module: &module,
                    entry_point: Some("taskMain"),
                    compilation_options: Default::default(),
                });

                wm.gpu.device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
                    label: Some(&label),
                    layout: Some(&layout),
                    task,
                    mesh: wgpu::MeshState {
                        module: &module,
                        entry_point: Some("meshMain"),
                        compilation_options: Default::default(),
                    },
                    primitive,
                    depth_stencil,
                    multisample: Default::default(),
                    fragment,
                    multiview: None,
                    cache: None,
                })
            } else {
                let shader_name = pipeline_config
                    .vertex_shader
                    .as_deref()
                    .or(pipeline_config.frag_shader.as_deref())
                    .unwrap_or(pipeline_name);
                let Some(shader) = WgslShader::init(
                    &ResourcePath(format!("wgpu_mc:shaders/{shader_name}.wgsl")),
                    &*wm.mc.resource_provider,
                    &wm.gpu.device,
                    "frag".into(),
                    "vert".into(),
                ) else {
                    log::error!("failed to load shader for pipeline {pipeline_name}");
                    continue;
                };

                let vertex_buffer = match &pipeline_config.geometry[..] {
                    "@geo_terrain_solid" | "@geo_terrain_cutout" | "@geo_terrain_translucent" => {
                        vec![]
                    }
                    "@geo_quad" => vec![QuadVertex::desc()],
                    _ => {
                        match geometry_vertex_layouts
                            .as_ref()
                            .and_then(|layouts| layouts.get(&pipeline_config.geometry))
                        {
                            None => unimplemented!(),
                            Some(layout) => layout.clone(),
                        }
                    }
                }
                .into_iter()
                .collect::<Vec<_>>();

                wm.gpu
                    .device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(&label),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &shader.module,
                            entry_point: Some("vert"),
                            compilation_options: Default::default(),
                            buffers: &vertex_buffer.iter().cloned().map(Some).collect::<Vec<_>>(),
                        },
                        primitive,
                        depth_stencil,
                        multisample: Default::default(),
                        fragment: (!pipeline_config.output.is_empty()).then(|| {
                            wgpu::FragmentState {
                                module: &shader.module,
                                entry_point: Some("frag"),
                                compilation_options: Default::default(),
                                targets: &fragment_targets,
                            }
                        }),
                        cache: None,
                        multiview_mask: None,
                    })
            };

            self.pipelines.insert(
                pipeline_name.clone(),
                BoundPipeline {
                    pipeline: render_pipeline,
                    bind_groups: wm_bind_groups,
                    config: pipeline_config.clone(),
                    _bind_group_layouts: owned_bind_group_layouts,
                },
            );
        }
    }

    pub fn new(
        wm: &WmRenderer,
        config: ShaderPackConfig,
        mut resources: HashMap<String, ResourceBacking>,
        custom_bind_groups: Option<HashMap<String, &wgpu::BindGroupLayout>>,
        custom_geometry: Option<HashMap<String, Vec<wgpu::VertexBufferLayout>>>,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        depth_compare: wgpu::CompareFunction,
        front_face: wgpu::FrontFace,
    ) -> Self {
        for (resource_id, shorthand) in &config.resources.resources {
            match shorthand {
                ShorthandResourceConfig::Int(_) => {}
                ShorthandResourceConfig::Float(_) => {}
                ShorthandResourceConfig::Mat3(_) => {}
                ShorthandResourceConfig::Mat4(_) => {}
                ShorthandResourceConfig::Longhand(LonghandResourceConfig { typed, .. }) => {
                    match typed {
                        TypeResourceConfig::Blob { .. } => {}
                        TypeResourceConfig::Texture3d { .. } => {}
                        TypeResourceConfig::Texture2d { src } => {
                            let tav = match wm
                                .mc
                                .resource_provider
                                .get_bytes(&ResourcePath::from(&src[..]))
                            {
                                Some(bytes) => match TextureAndView::from_image_file_bytes(
                                    &wm.gpu,
                                    &bytes,
                                    resource_id,
                                ) {
                                    Ok(tav) => tav,
                                    Err(error) => {
                                        log::warn!(
                                            "failed to decode graph texture resource {src}: {error}"
                                        );
                                        fallback_graph_texture(&wm.gpu, src, resource_id)
                                    }
                                },
                                None => {
                                    log::warn!(
                                        "missing graph texture resource {src}; using fallback"
                                    );
                                    fallback_graph_texture(&wm.gpu, src, resource_id)
                                }
                            };

                            resources.insert(
                                resource_id.clone(),
                                ResourceBacking::Texture2D(Arc::new(tav)),
                            );
                        }
                        TypeResourceConfig::TextureDepth => {}
                        TypeResourceConfig::F32 { .. } => {}
                        TypeResourceConfig::F64 { .. } => {}
                        TypeResourceConfig::I64 { .. } => {}
                        TypeResourceConfig::I32 { .. } => {}
                        TypeResourceConfig::Mat3(_) => {}
                        TypeResourceConfig::Mat4(_) => {}
                    }
                }
            }
        }

        let mut graph = Self {
            config,
            pipelines: LinkedHashMap::new(),
            resources,
            color_format,
            depth_format,
            depth_compare,
            front_face,
        };

        let textures = wm
            .mc
            .texture_manager
            .textures
            .get()
            .expect("textures not initialised");

        let block_textures = textures.get(BLOCK_TEXTURES).unwrap();

        graph.resources.extend([
            (
                "@texture_block_array".into(),
                ResourceBacking::Texture2D(block_textures.texture.clone()),
            ),
            (
                "@sampler".into(),
                ResourceBacking::Sampler(wm.mc.texture_manager.default_sampler.clone()),
            ),
        ]);

        // The Hi-Z debug pipelines declare mip textures that only exist once
        // the occlusion culler is created. Give them 1x1 placeholders so the
        // pipelines compile; the draw path swaps in the real mip views.
        let hiz_placeholder = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz debug placeholder"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hiz_placeholder_view = hiz_placeholder.create_view(&Default::default());
        let hiz_placeholder = Arc::new(TextureAndView {
            texture: hiz_placeholder,
            view: hiz_placeholder_view,
            format: wgpu::TextureFormat::R32Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        });
        for name in [
            "@texture_hiz_mip_0",
            "@texture_hiz_mip_2",
            "@texture_hiz_mip_4",
            "@texture_hiz_mip_6",
        ] {
            graph.resources.insert(
                name.into(),
                ResourceBacking::Texture2D(hiz_placeholder.clone()),
            );
        }

        graph.create_pipelines(wm, custom_bind_groups, custom_geometry);

        graph
    }

    /// Whether a compiled pipeline with this name is available.
    pub fn has_pipeline(&self, name: &str) -> bool {
        self.pipelines.contains_key(name)
    }

    /// Record the engine's terrain geometry into an existing host render pass.
    ///
    /// This is the integration step A hook: Minecraft owns the pass/attachments,
    /// while wgpu-mc owns the terrain pipeline, meshes, and draw list.
    pub fn render_terrain_into_pass(
        &self,
        wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
    ) {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            log::info!(
                "engine terrain pipelines: depth_prepass={} occlusion={}",
                self.has_pipeline("terrain_depth"),
                self.has_pipeline("occlusion"),
            );
        }
        // Let Minecraft own the sky for now. The engine sky shaders are kept
        // behind an opt-in so they can be debugged separately.
        if std::env::var_os("WGPU_MC_ENGINE_SKY").is_some() {
            self.render_sky_into_pass(wm, pass, scene);
        }
        // The occlusion task shader redraws every visible section (solid and
        // cutout quads) and records this frame's visibility for the next
        // prepass. The depth prepass + Hi-Z build happen in
        // `prepare_occlusion_frame`, before the host opens this pass.
        self.render_terrain_layer(wm, pass, scene, "occlusion", None);
        // The non-mesh translucent pipeline draws the GPU-sorted compacted
        // index buffer as one call.
        self.render_terrain_layer(wm, pass, scene, "terrain_translucent", Some(2));
        if scene.hiz_debug {
            let width = scene.depth_texture.width();
            let height = scene.depth_texture.height();
            self.render_hiz_debug(&wm.gpu.device, pass, width, height);
        }
    }

    pub fn render_terrain_into_pass_named(
        &self,
        wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
        pipeline_name: &str,
    ) {
        self.render_terrain_layer(wm, pass, scene, pipeline_name, None);
        if scene.hiz_debug {
            let width = scene.depth_texture.width();
            let height = scene.depth_texture.height();
            self.render_hiz_debug(&wm.gpu.device, pass, width, height);
        }
    }

    /// Build the occlusion prepass for the frame the host is about to record.
    ///
    /// This is the host-side half of the task/mesh terrain path, mirroring the
    /// demo's frame sequence: depth prepass (last frame's visible sections) ->
    /// Hi-Z build -> promote this frame's visibility. It must run *before* the
    /// host opens the render pass that [`Self::render_terrain_into_pass`] draws
    /// the `occlusion` pipeline into, because the prepass is submitted as its
    /// own command buffer.
    pub fn prepare_occlusion_frame(&self, wm: &WmRenderer, scene: &mut Scene) {
        if !self.has_pipeline("terrain_depth") || scene.mesh_shader.is_none() {
            return;
        }
        // The task/mesh shaders consume a single world->clip matrix; without
        // uploaded matrices there is nothing meaningful to rasterise.
        let Some(view_projection) = camera_view_projection() else {
            return;
        };

        {
            let mesh_shader = scene.mesh_shader.as_mut().unwrap();
            mesh_shader.sync_hiz_to(&wm.gpu, &scene.depth_texture);
            let groups_per_section = scene.section_table.max_quads().div_ceil(32).max(1);
            mesh_shader.write_frame_params(
                &wm.gpu.queue,
                view_projection,
                scene.camera_section_pos,
                groups_per_section,
            );
            mesh_shader.clear_rejected(&wm.gpu.queue);
        }

        let depth_view = scene
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            wm.gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("engine terrain depth prepass + hi-z"),
                });

        // The prepass reads last frame's visibility; promote it before the pass
        // and clear the buffer that the upcoming occlusion pass writes into.
        if let Some(mesh_shader) = scene.mesh_shader.as_ref() {
            mesh_shader.finish_frame(&mut encoder);
        }
        {
            // Depth-only pass: the slang task/mesh shader rasterises the
            // sections that were visible last frame into the scene depth
            // texture. Minecraft's reversed-Z convention clears to 0.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("engine terrain depth prepass (mesh tasks)"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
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
            self.render_terrain_into_pass_named(wm, &mut pass, scene, "terrain_depth");
        }
        if let Some(mesh_shader) = scene.mesh_shader.as_ref() {
            mesh_shader.build_hiz(&wm.gpu, &mut encoder);
        }
        // Submit the prepass separately so the occlusion pass (recorded into
        // the host's command buffer) cannot be scheduled before the Hi-Z chain
        // is written.
        wm.gpu.queue.submit([encoder.finish()]);
    }

    /// Draw the previously-visible solid sections into the Hi-Z prepass depth
    /// attachment. Called by [`OcclusionCuller::prepare`] inside its own render
    /// pass, before the main terrain pass.
    pub fn render_occlusion_prepass(
        &self,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
        sections: &[IVec3],
    ) {
        let Some(bound_pipeline) = self.pipelines.get("terrain_depth") else {
            return;
        };
        let Some(pipeline_config) = self.config.pipelines.pipelines.get("terrain_depth") else {
            return;
        };
        if sections.is_empty() {
            return;
        }
        pass.set_pipeline(&bound_pipeline.pipeline);
        for (index, bind_group) in &bound_pipeline.bind_groups {
            match bind_group {
                WmBindGroup::Resource(name) => match &name[..] {
                    "@bg_ssbo_chunks" => {
                        pass.set_bind_group(*index, &scene.chunk_buffer.bind_group, &[]);
                    }
                    _ => {}
                },
                WmBindGroup::Custom(bind_group) => {
                    pass.set_bind_group(*index, bind_group, &[]);
                }
            }
        }
        pass.set_index_buffer(scene.chunk_buffer.buffer.slice(..), IndexFormat::Uint32);
        let camera = scene.camera_section_pos;
        let section_offset = pipeline_config.immediates.iter().find_map(|(offset, resource)| {
            (resource == "@pc_section_position").then_some(*offset as u32)
        });
        for pos in sections {
            let Some(section) = scene.section_storage.get(pos) else {
                continue;
            };
            let Some(layer) = section.layers.first().and_then(Option::as_ref) else {
                continue;
            };
            let rel = ivec3(pos.x - camera.x, pos.y, pos.z - camera.y);
            if let Some(offset) = section_offset {
                pass.set_immediates(offset, bytemuck::cast_slice(&rel.to_array()));
            }
            pass.draw_indexed(
                layer.index_range.clone(),
                0,
                layer.vertex_range.start..layer.vertex_range.start + 1,
            );
        }
    }

    /// Overlay the Hi-Z mip chain in the top-left corner, one mip per panel,
    /// all with the same on-screen width. Debug only.
    pub fn render_hiz_debug(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass,
        width: u32,
        height: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        // The Hi-Z occlusion culler is being rewritten; the debug overlay is
        // disabled until it is wired back up.
        let _ = (device, width, height);
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);
    }

    /// Replace a texture resource and rebuild the custom bind groups of every
    /// pipeline that references it. Needed after a resize destroys and
    /// recreates a texture (e.g. the scene's depth texture).
    pub fn update_texture_resource(
        &mut self,
        device: &wgpu::Device,
        name: &str,
        backing: ResourceBacking,
    ) {
        self.resources.insert(name.to_string(), backing);
        for (_pipeline_name, bound) in self.pipelines.iter_mut() {
            let mut layout_index = 0usize;
            for ((slot, def), (_, bind_group)) in bound
                .config
                .bind_groups
                .iter()
                .zip(bound.bind_groups.iter_mut())
            {
                let BindGroupDef::Entries(entries) = def else {
                    continue;
                };
                let layout = &bound._bind_group_layouts[layout_index];
                layout_index += 1;
                if !entries.values().any(|resource| resource == name) {
                    continue;
                }
                let wgpu_entries: Vec<wgpu::BindGroupEntry> = entries
                    .iter()
                    .flat_map(|(index, resource_id)| {
                        self.resources
                            .get(resource_id)
                            .unwrap()
                            .get_bind_group_entries(*index as u32)
                    })
                    .collect();
                *bind_group = WmBindGroup::Custom(
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout,
                        entries: &wgpu_entries,
                    }),
                );
            }
        }
    }

    /// Draw a debug quad pipeline (e.g. a depth/Hi-Z blit) into a pass. The
    /// pipeline is looked up by name; its bind groups must be fully declared
    /// in the graph yaml. `vertex_buffer` holds `vertex_count` clip-space quad
    /// vertices matching the `@geo_quad` layout.
    pub fn render_debug_quad_into_pass(
        &self,
        pass: &mut wgpu::RenderPass,
        name: &str,
        vertex_buffer: &wgpu::Buffer,
        vertex_count: u32,
    ) {
        let Some(bound_pipeline) = self.pipelines.get(name) else {
            return;
        };
        pass.set_pipeline(&bound_pipeline.pipeline);
        for (index, bind_group) in &bound_pipeline.bind_groups {
            match bind_group {
                WmBindGroup::Custom(bind_group) => pass.set_bind_group(*index, bind_group, &[]),
                WmBindGroup::Resource(resource) => log::warn!(
                    "debug quad pipeline {name} references resource {resource}; not bound"
                ),
            }
        }
        pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        pass.draw(0..vertex_count, 0..1);
    }

    fn render_terrain_layer(
        &self,
        _wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
        pipeline_name: &str,
        layer_filter: Option<usize>,
    ) {
        let Some(bound_pipeline) = self.pipelines.get(pipeline_name) else {
            return;
        };
        let Some(pipeline_config) = self.config.pipelines.pipelines.get(pipeline_name) else {
            return;
        };

        // Minecraft may leave a scissor/viewport set for the section list it
        // was about to draw. The engine owns the full terrain pass, so reset
        // both to the whole attachment before drawing any section.
        let width = scene.depth_texture.width();
        let height = scene.depth_texture.height();
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);

        pass.set_pipeline(&bound_pipeline.pipeline);

        // Mesh-shader pipelines (taskMain/meshMain from slang) don't use the
        // per-section indexed path: the task shader iterates the section table
        // itself, driven by one bind group and one draw_mesh_tasks call.
        if pipeline_config.mesh_shader.is_some() {
            if let Some(mesh_shader) = &scene.mesh_shader {
                // One task workgroup per section; the task shader
                // DispatchMeshes the section's quad groups.
                log::info!(
                    "mesh draw {pipeline_name}: {} task groups",
                    scene.section_table.count()
                );
                pass.set_bind_group(0, &mesh_shader.task_shader_bind_group, &[]);
                // Fragment bind groups are user-declared in the pipeline config
                // and must not overlap group 0 (mesh intrinsics).
                for (index, bind_group) in &bound_pipeline.bind_groups {
                    if *index == 0 {
                        continue;
                    }
                    match bind_group {
                        WmBindGroup::Custom(bind_group) => {
                            pass.set_bind_group(*index, bind_group, &[])
                        }
                        WmBindGroup::Resource(name) => match &name[..] {
                            "@bg_ssbo_chunks" => {
                                pass.set_bind_group(*index, &scene.chunk_buffer.bind_group, &[]);
                            }
                            _ => log::warn!(
                                "mesh pipeline {pipeline_name} references resource {name}; not bound"
                            ),
                        },
                    }
                }
                pass.draw_mesh_tasks(scene.section_table.count(), 1, 1);
            } else {
                log::warn!("mesh pipeline {pipeline_name} but scene.mesh_shader is None");
            }
            return;
        }

        // The translucent layer is drawn from the GPU-compacted, GPU-sorted
        // buffers as a single call, so it needs its own bind group and index
        // buffer instead of the per-section path below.
        let translucent_frame = if layer_filter == Some(2) {
            scene.translucent_frame.as_ref()
        } else {
            None
        };

        for (index, bind_group) in &bound_pipeline.bind_groups {
            match bind_group {
                WmBindGroup::Resource(name) => match &name[..] {
                    "@bg_ssbo_chunks" => {
                        pass.set_bind_group(*index, &scene.chunk_buffer.bind_group, &[]);
                    }
                    "@bg_translucent" => {
                        if let Some(frame) = translucent_frame {
                            pass.set_bind_group(*index, &frame.bind_group, &[]);
                        }
                    }
                    _ => {}
                },
                WmBindGroup::Custom(bind_group) => {
                    pass.set_bind_group(*index, bind_group, &[]);
                }
            }
        }

        if let Some(frame) = translucent_frame {
            pass.set_index_buffer(frame.indices.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..frame.index_count, 0, 0..1);
            static TRANSLUCENT_FRAME: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let frame_number = TRANSLUCENT_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if frame_number % 300 == 0 {
                log::info!(
                    "translucent draw: {} faces, {} indices (unsorted compaction order)",
                    frame.face_count,
                    frame.index_count
                );
            }
            return;
        }
        if layer_filter == Some(2) {
            // No sorted frame means there was no translucent geometry: there is
            // nothing for the single-draw translucent pipeline to draw.
            return;
        }

        pass.set_index_buffer(scene.chunk_buffer.buffer.slice(..), IndexFormat::Uint32);

        let camera_pos = scene.camera_section_pos;
        let sections = &scene.section_storage;
        let radius = sections.width() + 2;

        let mut drawn_sections = 0usize;
        let mut drawn_indices = 0u64;
        let planes = camera_planes();
        // Resolve the section-position immediate once. Building a HashMap and
        // a fresh Vec per section showed up as allocation churn at ~10k draws
        // per frame.
        let section_offset = pipeline_config
            .immediates
            .iter()
            .find_map(|(offset, resource)| {
                (resource == "@pc_section_position").then_some(*offset as u32)
            });

        let draw_sections: Vec<(&IVec3, &crate::mc::chunk::Section)> =
            sections.iter().collect();

        for (pos, section) in draw_sections {
            if section.layers.iter().all(Option::is_none) {
                continue;
            }
            if layer_filter
                .is_some_and(|index| section.layers.get(index).is_none_or(Option::is_none))
            {
                continue;
            }
            let rel_pos = ivec3(pos.x - camera_pos.x, pos.y, pos.z - camera_pos.y);
            if rel_pos.x.abs() > radius || rel_pos.z.abs() > radius {
                continue;
            }
            if let Some(planes) = &planes {
                let min = [
                    rel_pos.x as f32 * 16.0,
                    rel_pos.y as f32 * 16.0,
                    rel_pos.z as f32 * 16.0,
                ];
                let max = [min[0] + 16.0, min[1] + 16.0, min[2] + 16.0];
                if !aabb_visible(planes, min, max) {
                    continue;
                }
            }

            if let Some(offset) = section_offset {
                pass.set_immediates(offset, bytemuck::cast_slice(&rel_pos.to_array()));
            }
            let mut drew = false;
            for (layer_index, layer) in section.layers.iter().enumerate() {
                if layer_filter.is_some_and(|index| index != layer_index) {
                    continue;
                }
                if let Some(layer) = layer {
                    let indices = (layer.index_range.end - layer.index_range.start) as u64;
                    drawn_indices += indices;
                    pass.draw_indexed(
                        layer.index_range.clone(),
                        0,
                        layer.vertex_range.start..layer.vertex_range.start + 1,
                    );
                    drew = true;
                }
            }
            if drew {
                drawn_sections += 1;
            }
        }

        static TERRAIN_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let frame = TERRAIN_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if frame % 300 == 0 {
            log::info!(
                "engine terrain frame {frame} layer={layer_filter:?}: sections={} width={} drawn={drawn_sections} indices={drawn_indices} buffer={:.1}/{:.1} MiB cam={camera_pos:?}",
                sections.iter().count(),
                sections.width(),
                sections.allocated_words() as f64 * 4.0 / (1024.0 * 1024.0),
                sections.capacity_words() as f64 * 4.0 / (1024.0 * 1024.0),
            );
        }
    }

    fn render_sky_into_pass(
        &self,
        wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
    ) {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let sky = scene.sky_state.load();
            log::info!(
                "sky pipelines: scatter={} fog={} sun_moon={} color={:?} brightness={}",
                self.has_pipeline("sky_scatter"),
                self.has_pipeline("sky_fog"),
                self.has_pipeline("sun_moon_cycle"),
                sky.color,
                sky.brightness,
            );
        }

        for pipeline_name in ["sky_scatter", "sky_fog", "sun_moon_cycle"] {
            let Some(bound_pipeline) = self.pipelines.get(pipeline_name) else {
                continue;
            };
            let Some(pipeline_config) = self.config.pipelines.pipelines.get(pipeline_name) else {
                continue;
            };

            pass.set_pipeline(&bound_pipeline.pipeline);
            for (index, bind_group) in &bound_pipeline.bind_groups {
                match bind_group {
                    WmBindGroup::Resource(_) => {}
                    WmBindGroup::Custom(bind_group) => {
                        pass.set_bind_group(*index, bind_group, &[]);
                    }
                }
            }
            set_push_constants(
                pipeline_config,
                pass,
                Some(get_environmental_push_constants(scene)),
            );

            match pipeline_config.geometry.as_str() {
                "@geo_sky_scatter" => {
                    let (vertices, indices) = SkyVertex::load_vertex_light_sky();
                    let vertex_buffer =
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: Some("light sky vertices"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: BufferUsages::VERTEX,
                        });
                    let index_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: Some("light sky indices"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: BufferUsages::INDEX,
                    });
                    pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                    pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..24, 0, 0..1);

                    let (vertices, indices) = SkyVertex::load_vertex_dark_sky();
                    let vertex_buffer =
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: Some("dark sky vertices"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: BufferUsages::VERTEX,
                        });
                    let index_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: Some("dark sky indices"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: BufferUsages::INDEX,
                    });
                    pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                    pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..24, 0, 0..1);
                }
                "@geo_sky_fog" => {
                    let (vertices, indices) = SkyVertex::load_fog_sphere();
                    let vertex_buffer =
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: Some("sky fog vertices"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: BufferUsages::VERTEX,
                        });
                    let index_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: Some("sky fog indices"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: BufferUsages::INDEX,
                    });
                    pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                    pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed(0..51, 0, 0..1);
                }
                "@geo_sun_moon" => {
                    let sun_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: Some("sun vertices"),
                        contents: bytemuck::cast_slice(&SunMoonVertex::load_vertex_sun()),
                        usage: BufferUsages::VERTEX,
                    });
                    let moon_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: Some("moon vertices"),
                        contents: bytemuck::cast_slice(&SunMoonVertex::load_vertex_moon(
                            scene.sky_state.load().moon_phase,
                        )),
                        usage: BufferUsages::VERTEX,
                    });
                    pass.set_vertex_buffer(0, sun_buffer.slice(..));
                    pass.draw(0..6, 0..1);
                    pass.set_vertex_buffer(0, moon_buffer.slice(..));
                    pass.draw(0..6, 0..1);
                }
                _ => {}
            }
        }
    }

    pub fn render(
        &self,
        wm: &WmRenderer,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        render_target: &wgpu::TextureView,
        clear_color: [f32; 3],
        geometry: &mut HashMap<String, Box<dyn Geometry>>,
        frustum: &Frustum<f32>,
    ) {
        let mut should_clear_depth = true;

        for (pipeline_name, bound_pipeline) in &self.pipelines {
            let pipeline_config = self.config.pipelines.pipelines.get(pipeline_name).unwrap();

            let depth_view = pipeline_config.depth.as_ref().and_then(|depth_texture| {
                if depth_texture == "@texture_depth" {
                    Some(
                        scene
                            .depth_texture
                            .create_view(&wgpu::TextureViewDescriptor {
                                label: None,
                                format: Some(self.depth_format),
                                dimension: Some(wgpu::TextureViewDimension::D2),
                                usage: Some(wgpu::TextureUsages::RENDER_ATTACHMENT),
                                aspect: Default::default(),
                                swizzle: Default::default(),
                                base_mip_level: 0,
                                mip_level_count: None,
                                base_array_layer: 0,
                                array_layer_count: None,
                            }),
                    )
                } else {
                    match self.resources.get(depth_texture) {
                        Some(ResourceBacking::Texture2D(view)) => Some(view.view.clone()),
                        _ => unimplemented!("Unknown depth target {}", depth_texture),
                    }
                }
            });
            let will_clear_depth = should_clear_depth;
            should_clear_depth = false;
            let depth_attachment =
                depth_view
                    .as_ref()
                    .map(|depth_view| RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(Operations {
                            load: if will_clear_depth {
                                LoadOp::Clear(1.0)
                            } else {
                                LoadOp::Load
                            },
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    });

            let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                color_attachments: &pipeline_config
                    .output
                    .iter()
                    .map(|texture_name| {
                        Some(RenderPassColorAttachment {
                            view: match &texture_name[..] {
                                "@framebuffer_texture" => render_target,
                                _ => unimplemented!(),
                            },
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: if !pipeline_config.clear {
                                    LoadOp::Load
                                } else {
                                    LoadOp::Clear(Color {
                                        r: clear_color[0] as f64,
                                        g: clear_color[1] as f64,
                                        b: clear_color[2] as f64,
                                        a: 1.0,
                                    })
                                },
                                store: StoreOp::Store,
                            },
                        })
                    })
                    .collect::<Vec<_>>(),
                depth_stencil_attachment: depth_attachment,
                multiview_mask: None,
            });

            match &pipeline_config.geometry[..] {
                "@geo_terrain" => {
                    let mesh_renderer: MeshShaderRenderer;
                    
                    
                    
                    render_pass.set_pipeline(&bound_pipeline.pipeline);

                    for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                        match bind_group {
                            WmBindGroup::Resource(name) => match &name[..] {
                                _ => unimplemented!(),
                            },
                            WmBindGroup::Custom(bind_group) => {
                                render_pass.set_bind_group(*index, bind_group, &[]);
                            }
                        }
                    }

                    
                }
                "@geo_entities" => {
                    render_pass.set_pipeline(&bound_pipeline.pipeline);

                    let instances = scene.entity_instances.clone();

                    for entity_instances in instances.values() {
                        for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                            match bind_group {
                                WmBindGroup::Resource(name) => match &name[..] {
                                    "@bg_entity" => {
                                        render_pass.set_bind_group(
                                            *index,
                                            Some(&*entity_instances.uploaded.bind_group),
                                            &[],
                                        );
                                    }
                                    _ => unimplemented!(),
                                },
                                WmBindGroup::Custom(bind_group) => {
                                    render_pass.set_bind_group(*index, bind_group, &[]);
                                }
                            }
                        }

                        let mut pc: HashMap<String, (Vec<u8>, ShaderStages)> = HashMap::new();
                        pc.insert(
                            "@pc_parts_per_entity".to_string(),
                            (
                                bytemuck::cast_slice(&[entity_instances.entity.parts.len() as u32])
                                    .to_vec(),
                                ShaderStages::VERTEX,
                            ),
                        );
                        set_push_constants(pipeline_config, &mut render_pass, Some(pc));

                        render_pass.set_vertex_buffer(0, entity_instances.entity.mesh.slice(..));
                        render_pass
                            .set_vertex_buffer(1, entity_instances.uploaded.instance_vbo.slice(..));

                        render_pass.draw(
                            0..entity_instances.entity.vertex_count,
                            0..entity_instances.capacity,
                        );
                    }
                }
                "@geo_sun_moon" => {
                    for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                        match bind_group {
                            WmBindGroup::Custom(bind_group) => {
                                render_pass.set_bind_group(*index, bind_group, &[]);
                            }
                            WmBindGroup::Resource(_) => {}
                        }
                    }
                    let sun_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(&SunMoonVertex::load_vertex_sun()),
                        usage: BufferUsages::VERTEX,
                    });
                    let moon_buffer = wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(&SunMoonVertex::load_vertex_moon(
                            scene.sky_state.load().moon_phase,
                        )),
                        usage: BufferUsages::VERTEX,
                    });

                    render_pass.set_pipeline(&bound_pipeline.pipeline);
                    let pc = get_environmental_push_constants(scene);
                    set_push_constants(pipeline_config, &mut render_pass, Some(pc));

                    render_pass.set_vertex_buffer(0, sun_buffer.slice(..));
                    render_pass.draw(0..6, 0..1);

                    render_pass.set_vertex_buffer(0, moon_buffer.slice(..));
                    render_pass.draw(0..6, 0..1);
                }
                "@geo_sky_scatter" => {
                    for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                        match bind_group {
                            WmBindGroup::Custom(bind_group) => {
                                render_pass.set_bind_group(*index, bind_group, &[]);
                            }
                            WmBindGroup::Resource(_) => {}
                        }
                    }

                    let (light_sky_vertices, light_sky_indices) =
                        SkyVertex::load_vertex_light_sky();
                    let light_sky_buffer = (
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&light_sky_vertices),
                            usage: BufferUsages::VERTEX,
                        }),
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&light_sky_indices),
                            usage: BufferUsages::INDEX,
                        }),
                    );

                    let (dark_sky_vertices, dark_sky_indices) = SkyVertex::load_vertex_dark_sky();
                    let dark_sky_buffer = (
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&dark_sky_vertices),
                            usage: BufferUsages::VERTEX,
                        }),
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&dark_sky_indices),
                            usage: BufferUsages::INDEX,
                        }),
                    );

                    render_pass.set_pipeline(&bound_pipeline.pipeline);
                    let pc = get_environmental_push_constants(scene);
                    set_push_constants(pipeline_config, &mut render_pass, Some(pc));

                    render_pass.set_vertex_buffer(0, light_sky_buffer.0.slice(..));
                    render_pass.set_index_buffer(light_sky_buffer.1.slice(..), IndexFormat::Uint32);
                    render_pass.draw_indexed(0..24, 0, 0..1);

                    render_pass.set_vertex_buffer(0, dark_sky_buffer.0.slice(..));
                    render_pass.set_index_buffer(dark_sky_buffer.1.slice(..), IndexFormat::Uint32);
                    render_pass.draw_indexed(0..24, 0, 0..1);
                }
                "@geo_sky_fog" => {
                    for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                        match bind_group {
                            WmBindGroup::Custom(bind_group) => {
                                render_pass.set_bind_group(*index, bind_group, &[]);
                            }
                            WmBindGroup::Resource(_) => {}
                        }
                    }

                    let (fog_sphere_vertices, fog_sphere_indices) = SkyVertex::load_fog_sphere();
                    let fog_sphere = (
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&fog_sphere_vertices),
                            usage: BufferUsages::VERTEX,
                        }),
                        wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&fog_sphere_indices),
                            usage: BufferUsages::INDEX,
                        }),
                    );

                    render_pass.set_pipeline(&bound_pipeline.pipeline);
                    let pc = get_environmental_push_constants(scene);
                    set_push_constants(pipeline_config, &mut render_pass, Some(pc));

                    render_pass.set_vertex_buffer(0, fog_sphere.0.slice(..));
                    render_pass.set_index_buffer(fog_sphere.1.slice(..), IndexFormat::Uint32);
                    render_pass.draw_indexed(0..51, 0, 0..1);
                }
                // "@geo_sky_stars" => {
                //     for (index, bind_group) in bound_pipeline.bind_groups.iter() {
                //         match bind_group {
                //             WmBindGroup::Custom(bind_group) => {
                //                 render_pass.set_bind_group(*index, bind_group, &[]);
                //             }
                //             WmBindGroup::Resource(_) => {}
                //         }
                //     }
                //     let stars_vertex_buffer = scene.stars_vertex_buffer.read();
                //     let stars_vertex = stars_vertex_buffer.as_ref().unwrap().slice(..);
                //
                //     let stars_index_buffer = scene.stars_index_buffer.read();
                //     let stars_index = stars_index_buffer.as_ref().unwrap().slice(..);
                //
                //     render_pass.set_pipeline(&bound_pipeline.pipeline);
                //     let pc = get_environmental_push_constants(scene);
                //     set_push_constants(pipeline_config, &mut render_pass, Some(pc));
                //
                //     render_pass.set_vertex_buffer(0, stars_vertex);
                //     render_pass.set_index_buffer(stars_index, IndexFormat::Uint32);
                //     render_pass.draw_indexed(0..*scene.stars_length.read(), 0, 0..1);
                // }
                _ => match geometry.get_mut(&pipeline_config.geometry) {
                    None => unimplemented!("Unknown geometry {}", &pipeline_config.geometry),
                    Some(geometry) => {
                        geometry.render(wm, self, bound_pipeline, &mut render_pass);
                    }
                },
            }
        }
    }
}

fn get_environmental_push_constants(scene: &Scene) -> HashMap<String, (Vec<u8>, ShaderStages)> {
    let sky = &scene.sky_state.load();
    let render_effects = &scene.render_effects.load();

    let mut pc: HashMap<String, (Vec<u8>, ShaderStages)> = HashMap::new();
    pc.insert(
        "@pc_environment_data".to_string(),
        (
            bytemuck::cast_slice(&[
                sky.angle,
                sky.brightness,
                sky.star_shimmer,
                render_effects.fog_start,
                render_effects.fog_end,
                render_effects.fog_shape,
                render_effects.fog_color[0],
                render_effects.fog_color[1],
                render_effects.fog_color[2],
                render_effects.fog_color[3],
                sky.color[0],
                sky.color[1],
                sky.color[2],
                render_effects.dimension_fog_color[0],
                render_effects.dimension_fog_color[1],
                render_effects.dimension_fog_color[2],
                render_effects.dimension_fog_color[3],
            ])
            .to_vec(),
            ShaderStages::VERTEX_FRAGMENT,
        ),
    );
    pc
}

pub fn set_push_constants(
    pipeline: &PipelineConfig,
    render_pass: &mut wgpu::RenderPass,
    push_constants: Option<HashMap<String, (Vec<u8>, wgpu::ShaderStages)>>,
) {
    pipeline.immediates.iter().for_each(|(offset, resource)| {
        match push_constants
            .as_ref()
            .and_then(|others| others.get(resource))
        {
            None => unimplemented!("Unknown push constant resource value"),
            Some((data, _stages)) => render_pass.set_immediates(*offset as u32, data),
        }
    });
}
