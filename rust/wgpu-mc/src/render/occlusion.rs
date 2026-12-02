//! Hi-Z occlusion culling.
//!
//! Each frame the renderer re-draws the sections that were visible in the
//! previous frame into a depth-only prepass with the current camera. The depth
//! is copied into an R32Float chain whose levels are conservative minimums
//! (the terrain pass is reversed-Z, so the smallest value is the farthest
//! surface). Sections are then tested against that chain; only sections whose
//! nearest point is behind the solid surface in every covered texel are
//! dropped.
//!
//! The kernels live in the rust-gpu `mesher-gpu` crate and are consumed through
//! the same SPIR-V -> WGSL path as the mesher.

use glam::{IVec2, IVec3, Mat4};
use wgpu::util::DeviceExt;

use crate::Gpu;
use crate::mc::Scene;
use crate::render::graph::RenderGraph;

/// Push constants for `hiz_copy_depth` / `hiz_next_mip`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HizMipParams {
    size: [u32; 2],
    _pad: [u32; 2],
}

/// Push constants for `occlusion_cull`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HizParams {
    view_projection: [f32; 16],
    screen_size: [u32; 2],
    mip_count: u32,
    _pad: u32,
}

const _: () = assert!(core::mem::size_of::<HizParams>() == 80);
const _: () = assert!(core::mem::size_of::<HizMipParams>() == 16);

#[derive(Debug)]
pub struct OcclusionCuller {
    copy_pipeline: wgpu::ComputePipeline,
    copy_layout: wgpu::BindGroupLayout,
    mip_pipeline: wgpu::ComputePipeline,
    mip_layout: wgpu::BindGroupLayout,
    cull_pipeline: wgpu::ComputePipeline,
    cull_layout: wgpu::BindGroupLayout,

    size: (u32, u32),
    mip_count: u32,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    hiz: wgpu::Texture,
    hiz_storage_views: Vec<wgpu::TextureView>,
    /// One sampled view per level, used by the Hi-Z debug overlay.
    hiz_debug_views: Vec<wgpu::TextureView>,
    hiz_sampled_view: wgpu::TextureView,
    /// Fullscreen clip-space quad used by the debug overlay pipelines.
    debug_quad: wgpu::Buffer,

    sections: wgpu::Buffer,
    visible: wgpu::Buffer,
    counter: wgpu::Buffer,
    staging: wgpu::Buffer,
    section_capacity: u32,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn storage_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::ReadWrite,
            format: wgpu::TextureFormat::R32Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

impl OcclusionCuller {
    pub fn supported(device: &wgpu::Device) -> bool {
        device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    }

    fn create_targets(
        gpu: &Gpu,
        width: u32,
        height: u32,
        mip_count: u32,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        Vec<wgpu::TextureView>,
        Vec<wgpu::TextureView>,
        wgpu::TextureView,
    ) {
        let depth = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("occlusion depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&Default::default());
        let hiz = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz chain"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let storage_views = (0..mip_count)
            .map(|mip| {
                hiz.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("hiz mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                    ..Default::default()
                })
            })
            .collect();
        let debug_views = (0..mip_count)
            .map(|mip| {
                hiz.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("hiz debug mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
                    ..Default::default()
                })
            })
            .collect();
        let sampled_view = hiz.create_view(&wgpu::TextureViewDescriptor {
            label: Some("hiz sampled"),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        (
            depth,
            depth_view,
            hiz,
            storage_views,
            debug_views,
            sampled_view,
        )
    }

    pub fn new(gpu: &Gpu, width: u32, height: u32) -> Self {
        let source = crate::mesher::gpu::block_shader_source();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("hiz occlusion"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                })
        };
        let copy_layout = layout(
            "hiz copy depth",
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_texture(1),
            ],
        );
        let mip_layout = layout("hiz mip", &[storage_texture(0), storage_texture(1)]);
        let cull_layout = layout(
            "hiz cull",
            &[
                storage(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(2, false),
                storage(3, false),
            ],
        );
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str, immediate_size: u32| {
            let pipeline_layout =
                gpu.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size,
                    });
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };

        let width = width.max(1);
        let height = height.max(1);
        let mip_count = 32 - width.max(height).leading_zeros();
        let (depth, depth_view, hiz, hiz_storage_views, hiz_debug_views, hiz_sampled_view) =
            Self::create_targets(gpu, width, height, mip_count);
        let quad_vertices: [[f32; 2]; 6] = [
            [-1.0, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ];
        let debug_quad = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hiz debug quad"),
                contents: bytemuck::cast_slice(&quad_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        Self {
            copy_pipeline: pipeline(&copy_layout, "hiz_copy_depth", 16),
            copy_layout,
            mip_pipeline: pipeline(&mip_layout, "hiz_next_mip", 16),
            mip_layout,
            cull_pipeline: pipeline(&cull_layout, "occlusion_cull", 80),
            cull_layout,
            size: (width, height),
            mip_count,
            depth,
            depth_view,
            hiz,
            hiz_storage_views,
            hiz_debug_views,
            hiz_sampled_view,
            debug_quad,
            sections: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("occlusion sections"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            visible: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("occlusion visible"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            counter: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("occlusion counter"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            staging: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("occlusion staging"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            section_capacity: 0,
        }
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.size == (width, height) && !self.hiz_storage_views.is_empty() {
            return;
        }
        self.size = (width, height);
        self.mip_count = 32 - width.max(height).leading_zeros();
        let (depth, depth_view, hiz, storage_views, debug_views, sampled_view) =
            Self::create_targets(gpu, width, height, self.mip_count);
        self.depth = depth;
        self.depth_view = depth_view;
        self.hiz = hiz;
        self.hiz_storage_views = storage_views;
        self.hiz_debug_views = debug_views;
        self.hiz_sampled_view = sampled_view;
    }

    fn ensure_capacity(&mut self, gpu: &Gpu, count: u32) {
        if count <= self.section_capacity {
            return;
        }
        let capacity = count.next_power_of_two().max(1024);
        self.section_capacity = capacity;
        let storage = wgpu::BufferUsages::STORAGE;
        self.sections = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion sections"),
            size: capacity as u64 * 16,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.visible = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion visible"),
            size: capacity as u64 * 4,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion staging"),
            size: 4 + capacity as u64 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }

    pub fn mip_view(&self, mip: u32) -> Option<&wgpu::TextureView> {
        self.hiz_debug_views.get(mip as usize)
    }

    pub fn mip_count(&self) -> u32 {
        self.mip_count
    }

    pub fn debug_quad(&self) -> &wgpu::Buffer {
        &self.debug_quad
    }

    /// Record the prepass, build the Hi-Z chain, cull `candidates`, and return
    /// the subset of candidates that is not conservatively occluded.
    ///
    /// This blocks on a readback of the visible list. That keeps the result
    /// current for the frame that is about to be drawn; it is fine for the
    /// demo, and a later GPU-driven draw list can replace the readback.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        graph: &RenderGraph,
        scene: &Scene,
        prepass: &[IVec3],
        candidates: &[IVec3],
        camera_section: IVec2,
        view_projection: Mat4,
    ) -> Option<Vec<IVec3>> {
        if candidates.is_empty() {
            return Some(Vec::new());
        }
        self.ensure_capacity(gpu, candidates.len() as u32);

        let mut coords = Vec::with_capacity(candidates.len());
        for pos in candidates {
            coords.push([
                pos.x - camera_section.x,
                pos.y,
                pos.z - camera_section.y,
                0,
            ]);
        }
        gpu.queue.write_buffer(
            &self.sections,
            0,
            bytemuck::cast_slice(&coords),
        );
        gpu.queue.write_buffer(&self.counter, 0, &0u32.to_le_bytes());

        let mip_params = |size: (u32, u32)| HizMipParams {
            size: [size.0, size.1],
            _pad: [0, 0],
        };
        let cull_params = HizParams {
            view_projection: view_projection.to_cols_array(),
            screen_size: [self.size.0, self.size.1],
            mip_count: self.mip_count,
            _pad: 0,
        };

        let bind = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries,
            })
        };
        let copy_bind = bind(
            &self.copy_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_storage_views[0]),
                },
            ],
        );
        let cull_bind = bind(
            &self.cull_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sections.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_sampled_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.visible.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.counter.as_entire_binding(),
                },
            ],
        );

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occlusion depth prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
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
            pass.set_viewport(
                0.0,
                0.0,
                self.size.0 as f32,
                self.size.1 as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(0, 0, self.size.0, self.size.1);
            graph.render_occlusion_prepass(&mut pass, scene, prepass);
        }

        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.copy_pipeline);
            pass.set_bind_group(0, &copy_bind, &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&mip_params(self.size)));
            // Workgroup size is (64, 1, 1): one row per workgroup in Y, so the
            // Y dispatch must be the number of rows, not rows / 64.
            pass.dispatch_workgroups(self.size.0.div_ceil(64), self.size.1, 1);
        }

        for lod in 1..self.mip_count {
            let src = (
                (self.size.0 >> (lod - 1)).max(1),
                (self.size.1 >> (lod - 1)).max(1),
            );
            let dst = (
                (self.size.0 >> lod).max(1),
                (self.size.1 >> lod).max(1),
            );
            let mip_bind = bind(
                &self.mip_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &self.hiz_storage_views[(lod - 1) as usize],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &self.hiz_storage_views[lod as usize],
                        ),
                    },
                ],
            );
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.mip_pipeline);
            pass.set_bind_group(0, &mip_bind, &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&mip_params(src)));
            pass.dispatch_workgroups(dst.0.div_ceil(64), dst.1, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.cull_pipeline);
            pass.set_bind_group(0, &cull_bind, &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&cull_params));
            pass.dispatch_workgroups((candidates.len() as u32).div_ceil(64), 1, 1);
        }

        let visible_bytes = candidates.len() as u64 * 4;
        encoder.copy_buffer_to_buffer(&self.counter, 0, &self.staging, 0, 4);
        encoder.copy_buffer_to_buffer(&self.visible, 0, &self.staging, 4, visible_bytes);
        gpu.queue.submit(Some(encoder.finish()));

        let slice = self.staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if receiver.recv().ok().and_then(Result::ok).is_none() {
            return None;
        }
        let data = slice.get_mapped_range().ok()?;
        let count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
        let count = count.min(candidates.len());
        let mut visible = Vec::with_capacity(count);
        for i in 0..count {
            let offset = 4 + i * 4;
            let index = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            if let Some(pos) = candidates.get(index) {
                visible.push(*pos);
            }
        }
        drop(data);
        self.staging.unmap();
        Some(visible)
    }
}
