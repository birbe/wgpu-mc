use std::num::NonZeroU32;
use bytemuck::Pod;
use encase::ShaderType;
use glam::{IVec3, Mat4, UVec2};
use wgpu::{BufferAddress, CommandEncoder, ComputePipeline, RenderPass, RenderPipeline, StorageTextureAccess, TextureFormat};
use wgpu::TextureFormat::P010;
use crate::mc::chunk::SectionStorage;
use crate::texture::{BindableTexture, TextureAndView};
use crate::{Gpu, WmRenderer};
use crate::render::texture_array::TextureArray;

const VISIBILITY_BUFFER_SIZE_BYTES: BufferAddress = 8000;

#[repr(C)]
#[derive(Copy, Clone, ShaderType)]
//A single element in the contiguous buffer that describes the sections to the task shader
struct GpuSectionInfo {
    pos: [u32; 3],
    buffer_start: u32,
    //How many quads in this section
    quad_count: u32
}

struct SectionInfoUpdate {
    pub info_index: u32,
    pub new_info: GpuSectionInfo
}

struct SectionInfoBufferHelper {
    //A list of updates that need to be uploaded into the buffer
    pub updates: Vec<SectionInfoUpdate>
}

struct HizChain {
    //Copies the depth texture into the initial mip texture level in the mip chain
    pub copy_depth_pipeline: ComputePipeline,
    //Generates successively smaller mips
    pub next_mip_pipeline: ComputePipeline,
    depth_size: UVec2,
    mip_count: u32,

    pub texture_array_bind_group_layout: wgpu::BindGroupLayout,
    pub depth_texture_array: wgpu::BindGroup,
    pub depth_mip_levels: Vec<wgpu::TextureView>
}

impl HizChain {

    fn new(wm: &WmRenderer) -> Self {
        let copy_layout = wm.gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[
                wm.bind_group_layouts.get("texture_depth"),
                //Mip chain
            ],
            immediate_size: 0,
        });

        //AGENT: fill in
        let next_mip_bind_group_layout = wm.gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });

        let next_mip = wm.gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[
                Some(&next_mip_bind_group_layout)
            ],
            //Mip index
            immediate_size: 4,
        });

        let texture_array = wm.gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    //upper bound for mip chain size is hardcoded to 2^13 = 8192 which is a good max size. 2^13 = 8192, index 0 is the first mip, we need up to index 13 thus count is 14
                    count: Some(
                        NonZeroU32::new(14).unwrap()
                    ),
                }
            ],
        });

        HizChain {
            copy_depth_pipeline: (),
            next_mip_pipeline: (),
        }
    }

    fn size(&self) -> UVec2 {
        self.depth_size
    }

    ///Generates the texture array
    fn generate_texture_array(gpu: &Gpu, new_size: UVec2, texture_array_bind_group_layout: &wgpu::BindGroupLayout) -> (wgpu::BindGroup, Vec<wgpu::TextureView>) {

        let dim_size = new_size.max_element();
        let mip_count = dim_size.ilog2() + 1;

        let depth_mip_levels: Vec<wgpu::Texture> = (0..mip_count).map(|mip_level| {
            let mip_w = new_size.x / 2u32.pow(mip_level);
            let mip_h = new_size.y / 2u32.pow(mip_level);

            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("Hi-z Mip Texture {mip_level} [{mip_w}x{mip_h}]")),
                size: Default::default(),
                mip_level_count: 0,
                sample_count: 0,
                dimension: wgpu::TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[TextureFormat::R32Float],
                texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
            })
        }).collect();

        let views: Vec<wgpu::TextureView> = depth_mip_levels.iter().map(|texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("Hi-z Mip View"),
                format: Some(TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST),
                aspect: wgpu::TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: Default::default(),
            })
        }).collect();

        let views_borrowed = views.iter().collect::<Vec<_>>();

        (gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &texture_array_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureViewArray(
                        &views_borrowed
                    ),
                }
            ]
        }), views)
    }

    ///size = max(w,h) of the depth texture
    fn build_hiz_pyramid(&mut self, encoder: &mut CommandEncoder, depth_texture: &wgpu::BindGroup) {
        let mut mip_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });

        mip_pass.set_bind_group(0, depth_texture, &[]);
        mip_pass.set_bind_group(1, &self.depth_texture_array, &[]);
        mip_pass.set_pipeline(&self.copy_depth_pipeline);
        mip_pass.dispatch_workgroups(self.depth_size.x, self.depth_size.y, 1);

        for mip in 1..self.mip_count {
            mip_pass.set_pipeline(&self.next_mip_pipeline);

            mip_pass.set_bind_group(0, &self.depth_texture_array, &[]);
            
            let mip_w = self.depth_size.x / 2u32.pow(mip);
            let mip_h = self.depth_size.x / 2u32.pow(mip);

            mip_pass.set_immediates(0, &u32::to_le_bytes(mip));
            mip_pass.dispatch_workgroups(mip_w, mip_h, 1);
        }
    }

}

pub struct MeshShaderRenderer {
    pub task_shader_bind_group: wgpu::BindGroup,
    pub hiz_chain: HizChain,

    pub depth_pass_shader: RenderPipeline,
    pub depth_view: TextureAndView,

    pub previous_visibility: wgpu::Buffer,
    pub current_visibility: wgpu::Buffer,
    pub rejected_count: wgpu::Buffer
}

impl MeshShaderRenderer {

    //AGENT: fill in
    fn new(gpu: &Gpu) -> Self {
        Self {
            task_shader_bind_group: (),
            hiz_chain: HizChain {},
            depth_pass_shader: (),
            depth_view: TextureAndView {},
        }
    }

    fn create_bind_group(gpu: &Gpu) {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                //Previous visibility buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                //Current visibility buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                //Rejected sections buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                //Rejected sections atomic index
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                //Section info buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    }

    pub fn depth_pass(&mut self, command_encoder: &mut CommandEncoder, render_pipeline: RenderPipeline, proj: Mat4) {

        //TODO
        let last_frame_section_count: u32 = 0;
        let current_section_count: u32 = 0;

        //Depth pre-pass

        let mut depth_render_pass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Old visibility pass + section rejection"),
            color_attachments: &[],
            depth_stencil_attachment: Some(
                wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view.view,
                    depth_ops: Some(Default::default()),
                    stencil_ops: None,
                }
            ),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        depth_render_pass.set_pipeline(&self.depth_pass_shader);
        depth_render_pass.set_bind_group(0, &self.task_shader_bind_group, &[]);
        //Provide the new projection
        depth_render_pass.set_immediates(0, bytemuck::bytes_of(&proj.to_cols_array()));
        depth_render_pass.draw_mesh_tasks(last_frame_section_count, 0, 0);

        drop(depth_render_pass);

        generate_hiz_chain(self);

        command_encoder.copy_buffer_to_buffer(&self.current_visibility, 0, &self.previous_visibility, 0, VISIBILITY_BUFFER_SIZE_BYTES);
        command_encoder.clear_buffer(&self.current_visibility, 0, Some(VISIBILITY_BUFFER_SIZE_BYTES));
    }

}

fn generate_hiz_chain(p0: &mut MeshShaderRenderer) {
    todo!()
}

fn get_section_count() -> u32 {
    todo!()
}