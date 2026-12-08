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
use crate::render::entity::InstanceVertex;
use crate::mc::resource::ResourcePath;
use crate::render::entity::EntityVertex;
use crate::render::pipeline::BLOCK_TEXTURES;
use crate::render::terrain::MeshShaderRenderer;
use crate::texture::TextureAndView;
use crate::graph::pack_config::{
    BindGroupDef, LonghandResourceConfig, PipelineConfig, ShaderPackConfig, ShorthandResourceConfig,
    TypeResourceConfig,
};

pub mod shader;
pub mod pack_config;
pub mod compilation;
pub mod dispatch;

/// Camera matrices uploaded by the host every frame. They are used to build a
/// frustum for the in-game terrain draw, which otherwise has to submit every
/// loaded section.
static CAMERA_PROJECTION: parking_lot::Mutex<Option<[f32; 16]>> = parking_lot::Mutex::new(None);
static CAMERA_VIEW: parking_lot::Mutex<Option<[f32; 16]>> = parking_lot::Mutex::new(None);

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
                        _ => unimplemented!()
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

        let mut block_resources: Vec<(String, ResourceBacking)> = vec![(
            "@texture_block_array".into(),
            ResourceBacking::Texture2D(block_textures.texture.clone()),
        )];
        for (page, view) in block_textures.pages().iter().enumerate().skip(1) {
            block_resources.push((
                format!("@texture_block_array_{page}"),
                ResourceBacking::Texture2D(view.clone()),
            ));
        }
        block_resources.push((
            "@sampler".into(),
            ResourceBacking::Sampler(wm.mc.texture_manager.default_sampler.clone()),
        ));
        graph.resources.extend(block_resources);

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
        self.render_terrain_into_pass_named_layer(wm, pass, scene, pipeline_name, None);
    }

    /// Named terrain draw with an optional render-layer filter. The
    /// translucent pass uses `Some(2)` so it draws the compacted translucent
    /// index buffer instead of the per-section list.
    pub fn render_terrain_into_pass_named_layer(
        &self,
        wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
        pipeline_name: &str,
        layer_filter: Option<usize>,
    ) {
        self.render_terrain_layer(wm, pass, scene, pipeline_name, layer_filter);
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
                scene.animation_time,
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
