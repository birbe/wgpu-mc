use crate::Gpu;
use bytemuck::{Pod, Zeroable};
use glam::UVec2;
use wgpu::{CommandEncoder, ComputePipeline, StorageTextureAccess, TextureFormat};

/// Push constants for the mesher-gpu `hiz_copy_depth` kernel.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HizCopyParams {
    size: [u32; 2],
    _pad: [u32; 2],
}

pub enum HizChainNotify {
    Recreated,
    Same
}

/// The Hi-Z chain: one 2D texture array whose layer `i` is mip level `i`. The
/// mesher-gpu kernels (`hiz_copy_depth`, `hiz_next_mip`) fill it as read-write
/// storage; the occlusion task shaders read it back as a sampled 2D array.
pub struct HizChain {
    copy_depth_pipeline: ComputePipeline,
    next_mip_pipeline: ComputePipeline,
    copy_depth_bind_group_layout: wgpu::BindGroupLayout,
    next_mip_bind_group_layout: wgpu::BindGroupLayout,

    depth_size: UVec2,
    mip_count: u32,
    texture: wgpu::Texture,
    /// Whole-chain storage view (layer `i` = mip `i`), write-only access for
    /// the depth copy.
    write_view: wgpu::TextureView,
    /// Whole-chain storage view with read-write access for the mip reductions.
    read_write_view: wgpu::TextureView,
    /// Sampled whole-chain view; this is what `TaskInput.hizChain` binds as.
    pub(crate) sampled_view: wgpu::TextureView,
    /// Copy bind group: depth source + chain. Recreated whenever the depth
    /// texture is resized.
    copy_bind_group: Option<wgpu::BindGroup>,
}

impl HizChain {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        // The kernels live in the mesher-gpu SPIR-V module alongside the block
        // mesher; block_shader_source translates the whole module to WGSL.
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesher-gpu (Hi-Z kernels)"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(
                crate::mesher::gpu::block_shader_source(),
            )),
        });

        let copy_depth_bind_group_layout =
            gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hiz copy bind group layout"),
                entries: &[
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            // The rust-gpu kernels declare their storage
                            // images read-write, so the view must match even
                            // though the copy kernel only stores.
                            access: StorageTextureAccess::ReadWrite,
                            format: TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });

        let next_mip_bind_group_layout =
            gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hiz next mip bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                }],
            });

        let copy_depth_pipeline = gpu.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("hiz copy depth"),
                layout: Some(&gpu.device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&copy_depth_bind_group_layout)],
                        immediate_size: std::mem::size_of::<HizCopyParams>() as u32,
                    },
                )),
                module: &module,
                entry_point: Some("hiz_copy_depth"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let next_mip_pipeline = gpu.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("hiz next mip"),
                layout: Some(&gpu.device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&next_mip_bind_group_layout)],
                        immediate_size: 4,
                    },
                )),
                module: &module,
                entry_point: Some("hiz_next_mip"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let texture = Self::create_texture(gpu, UVec2::ONE);
        let make_view = |texture: &wgpu::Texture, usage: wgpu::TextureUsages, label: &str| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                format: Some(TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                usage: Some(usage),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: Default::default(),
            })
        };
        Self {
            copy_depth_pipeline,
            next_mip_pipeline,
            copy_depth_bind_group_layout,
            next_mip_bind_group_layout,
            depth_size: UVec2::ONE,
            mip_count: 1,
            write_view: make_view(&texture, wgpu::TextureUsages::STORAGE_BINDING, "hi-z chain storage (write)"),
            read_write_view: make_view(&texture, wgpu::TextureUsages::STORAGE_BINDING, "hi-z chain storage (read-write)"),
            sampled_view: make_view(&texture, wgpu::TextureUsages::TEXTURE_BINDING, "hi-z chain sampled"),
            copy_bind_group: None,
            texture,
        }
    }

    pub fn clear_bind_group(&mut self) {
        self.copy_bind_group = None;
    }
    
    pub fn depth_size(&self) -> UVec2 {
        self.depth_size
    }

    fn create_texture(gpu: &Gpu, size: UVec2) -> wgpu::Texture {
        let dim_size = size.max_element();
        let mip_count = dim_size.ilog2() + 1;
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-z chain"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: mip_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        })
    }
    
    pub(crate) fn mip_count(&self) -> u32 {
        self.mip_count
    }

    /// Recreate the chain if the depth texture changed size. Returns `true`
    /// when the texture or its views were recreated, so callers can rebuild
    /// any bind groups that reference the old views.
    #[must_use]
    pub(crate) fn sync_size(&mut self, gpu: &Gpu, depth_texture: &wgpu::Texture) -> HizChainNotify {
        let size = UVec2::new(depth_texture.width(), depth_texture.height());
        if size == self.depth_size && self.copy_bind_group.is_some() {
            return HizChainNotify::Same;
        }

        let mut recreated = false;
        let dim_size = size.max_element();
        let mip_count = dim_size.ilog2() + 1;
        if size != self.depth_size || self.texture.depth_or_array_layers() != mip_count {
            recreated = true;
            self.texture = Self::create_texture(gpu, size);
            self.write_view = self.texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("hi-z chain storage (write)"),
                format: Some(TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: Default::default(),
            });
            self.read_write_view = self.texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("hi-z chain storage (read-write)"),
                format: Some(TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: Default::default(),
            });
            self.sampled_view = self.texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("hi-z chain sampled"),
                format: Some(TextureFormat::R32Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: Default::default(),
            });
        }

        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("hi-z depth source"),
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
            swizzle: Default::default(),
        });

        self.copy_bind_group =
            Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hiz copy bind group"),
                layout: &self.copy_depth_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.write_view),
                    },
                ],
            }));

        self.depth_size = size;
        self.mip_count = mip_count;
        if recreated { HizChainNotify::Recreated } else { HizChainNotify::Same }
    }

    fn next_mip_bind_group(&self, gpu: &Gpu) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hiz next mip bind group"),
            layout: &self.next_mip_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&self.read_write_view),
            }],
        })
    }

    /// Fill layer 0 from the depth prepass, then reduce down the chain.
    /// Call once per frame, after the depth prepass render pass has finished.
    pub fn build_hiz_pyramid(&self, gpu: &Gpu, encoder: &mut CommandEncoder) {
        let Some(copy_bind_group) = self.copy_bind_group.as_ref() else {
            return;
        };
        let next_mip_bind_group = self.next_mip_bind_group(gpu);

        let mut mip_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hi-z chain build"),
            timestamp_writes: None,
        });

        // Layer 0: copy the depth prepass. The kernels use 1D 64-thread
        // workgroups linearised over x, so dispatch (ceil(w / 64), h, 1).
        mip_pass.set_pipeline(&self.copy_depth_pipeline);
        mip_pass.set_bind_group(0, copy_bind_group, &[]);
        let params = HizCopyParams {
            size: self.depth_size.to_array(),
            _pad: [0; 2],
        };
        mip_pass.set_immediates(0, bytemuck::bytes_of(&params));
        mip_pass.dispatch_workgroups(
            self.depth_size.x.div_ceil(64),
            self.depth_size.y,
            1,
        );

        // Layers 1..: reduce 2x2 footprints of the previous layer. The kernel
        // derives the source size from the texture itself; only the
        // destination mip index is pushed.
        for mip in 1..self.mip_count {
            let dst_w = (self.depth_size.x >> mip).max(1);
            let dst_h = (self.depth_size.y >> mip).max(1);
            mip_pass.set_pipeline(&self.next_mip_pipeline);
            mip_pass.set_bind_group(0, &next_mip_bind_group, &[]);
            mip_pass.set_immediates(0, &mip.to_le_bytes());
            mip_pass.dispatch_workgroups(dst_w.div_ceil(64), dst_h, 1);
        }
    }
}