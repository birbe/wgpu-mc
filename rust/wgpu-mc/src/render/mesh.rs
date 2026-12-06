use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{IVec2, IVec3, Mat4, UVec2};
use wgpu::{BufferAddress, CommandEncoder, ComputePipeline, RenderPipeline, StorageTextureAccess, TextureFormat};
use wgpu::util::DeviceExt;

use crate::mc::chunk::SectionStorage;
use crate::texture::TextureAndView;
use crate::util::BindableBuffer;
use crate::{Gpu, WmRenderer};

/// Slot capacity of the section table. The visibility bitmasks are one bit per
/// slot, so this must stay within `VISIBILITY_BUFFER_SIZE_BYTES * 8`.
pub const MAX_SECTIONS: u32 = 65536;
/// One bit per section slot, double-buffered (previous/current frame).
pub const VISIBILITY_BUFFER_SIZE_BYTES: BufferAddress = MAX_SECTIONS as BufferAddress / 8;

/// Mirror of `SectionInfo` in `section_common.slang` (32 bytes, std430 stride).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSectionInfo {
    /// Section min corner in world blocks. The shaders subtract
    /// `cameraSection` before the view-projection.
    pub pos: [i32; 3],
    /// Word offset of the solid layer's first packed-quad word in the section
    /// buffer.
    pub solid_start: u32,
    pub solid_quads: u32,
    /// Same, for the cutout layer.
    pub cutout_start: u32,
    pub cutout_quads: u32,
    /// 0 = empty slot; task shaders early-out on this.
    pub valid: u32,
}

const _: () = assert!(std::mem::size_of::<GpuSectionInfo>() == 32);

/// CPU-side slot table mirroring [`SectionStorage`] into a GPU storage buffer
/// that the task/mesh shaders index as `sections[slot]`.
///
/// Slots are stable for the lifetime of a section: a re-mesh updates the
/// slot's offsets in place, a removal zeroes it (`valid = 0`) and frees the
/// slot. Because slots are stable, the visibility bitmasks stay meaningful
/// across chunk updates without any re-indexing.
///
/// [`sync`] is called once per `submit_chunk_updates`; it diffs the table
/// against the storage and queues byte-precise writes for changed slots, so
/// per-frame upload cost is proportional to what actually changed.
pub struct SectionTable {
    entries: Vec<GpuSectionInfo>,
    slots: HashMap<IVec3, u32>,
    free: Vec<u32>,
    high_water: u32,
    /// Largest per-section quad count among live entries (payload-free mesh
    /// dispatch sizing).
    max_quads: u32,
    buffer: Arc<wgpu::Buffer>,
    dirty: Vec<u32>,
}

impl SectionTable {
    pub fn new(gpu: &Gpu) -> Self {
        let buffer = Arc::new(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("section table"),
            size: MAX_SECTIONS as u64 * std::mem::size_of::<GpuSectionInfo>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        Self {
            // Entries start zeroed (valid = 0) both here and on the GPU.
            entries: vec![GpuSectionInfo::default(); MAX_SECTIONS as usize],
            slots: HashMap::new(),
            free: Vec::new(),
            high_water: 0,
            max_quads: 0,
            buffer,
            dirty: Vec::new(),
        }
    }

    pub fn buffer(&self) -> &Arc<wgpu::Buffer> {
        &self.buffer
    }

    /// Draw group count for the task shaders: one `numthreads(1,1,1)` task
    /// group per slot up to the high-water mark.
    pub fn count(&self) -> u32 {
        self.high_water
    }

    /// Largest per-section quad count among live entries.
    pub fn max_quads(&self) -> u32 {
        self.max_quads
    }

    /// Number of live sections.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Reconcile the table against `storage`: every section with geometry gets
    /// a slot with its current belt offsets, every vanished section is freed.
    /// Covers all mutation paths (`replace_sizes`, `trim`, `clear`) without
    /// needing callbacks from them.
    pub fn sync(&mut self, storage: &SectionStorage) {
        for (pos, section) in storage.iter() {
            // Solid and cutout carry depth; translucent is excluded. The
            // shaders address quads via `offset + quad * 16` words (4 vertices
            // x 4 words per packed quad), so store the offset in WORD units —
            // the belt allocator does not align ranges to quad boundaries.
            let layer = |index: usize| -> (u32, u32) {
                match section.layers.get(index).and_then(Option::as_ref) {
                    Some(range) => (
                        range.vertex_range.start,
                        (range.vertex_range.end - range.vertex_range.start) / 16,
                    ),
                    None => (0, 0),
                }
            };
            let (solid_start, solid_quads) = layer(0);
            let (cutout_start, cutout_quads) = layer(1);

            let entry = GpuSectionInfo {
                pos: [pos.x * 16, pos.y * 16, pos.z * 16],
                solid_start,
                solid_quads,
                cutout_start,
                cutout_quads,
                valid: 1,
            };

            match self.slots.get(pos) {
                Some(&slot) => {
                    if self.entries[slot as usize] != entry {
                        self.entries[slot as usize] = entry;
                        self.dirty.push(slot);
                    }
                }
                None => {
                    let slot = self.allocate_slot(*pos);
                    self.entries[slot as usize] = entry;
                    self.dirty.push(slot);
                }
            }
        }

        // Free slots whose section vanished from the storage.
        let vanished: Vec<IVec3> = self
            .slots
            .keys()
            .copied()
            .filter(|pos| storage.get(pos).is_none())
            .collect();
        for pos in vanished {
            self.remove(pos);
        }

        // Refresh the dispatch sizing input (payload-free mesh path).
        self.max_quads = self.entries[..self.high_water as usize]
            .iter()
            .filter(|e| e.valid == 1)
            .map(|e| e.solid_quads + e.cutout_quads)
            .max()
            .unwrap_or(0);
    }

    fn allocate_slot(&mut self, pos: IVec3) -> u32 {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                assert!(
                    self.high_water < MAX_SECTIONS,
                    "section table exhausted ({MAX_SECTIONS} slots)"
                );
                let slot = self.high_water;
                self.high_water += 1;
                slot
            }
        };
        self.slots.insert(pos, slot);
        slot
    }

    fn remove(&mut self, pos: IVec3) {
        let Some(slot) = self.slots.remove(&pos) else {
            return;
        };
        self.entries[slot as usize] = GpuSectionInfo::default();
        self.dirty.push(slot);
        self.free.push(slot);
    }

    /// Upload pending slot writes.
    pub fn flush(&mut self, queue: &wgpu::Queue) {
        for slot in std::mem::take(&mut self.dirty) {
            queue.write_buffer(
                &self.buffer,
                slot as u64 * std::mem::size_of::<GpuSectionInfo>() as u64,
                bytemuck::bytes_of(&self.entries[slot as usize]),
            );
        }
    }
}

/// Push constants for the mesher-gpu `hiz_copy_depth` kernel.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HizCopyParams {
    size: [u32; 2],
    _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<HizCopyParams>() == 16);

/// The Hi-Z chain: one 2D texture array whose layer `i` is mip level `i`. The
/// mesher-gpu kernels (`hiz_copy_depth`, `hiz_next_mip`) fill it as read-write
/// storage; the occlusion task shaders read it back as a sampled 2D array.
struct HizChain {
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
    sampled_view: wgpu::TextureView,
    /// Copy bind group: depth source + chain. Recreated whenever the depth
    /// texture is resized.
    copy_bind_group: Option<wgpu::BindGroup>,
}

impl HizChain {
    fn new(gpu: &Gpu) -> Self {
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

    /// Recreate the chain if the depth texture changed size. Returns `true`
    /// when the texture or its views were recreated, so callers can rebuild
    /// any bind groups that reference the old views.
    fn sync_size(&mut self, gpu: &Gpu, depth_texture: &wgpu::Texture) -> bool {
        let size = UVec2::new(depth_texture.width(), depth_texture.height());
        if size == self.depth_size && self.copy_bind_group.is_some() {
            return false;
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
        recreated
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
    fn build_hiz_pyramid(&self, gpu: &Gpu, encoder: &mut CommandEncoder) {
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

/// Per-frame shader constants, laid out to match the default constant buffer
/// Slang generates for the non-resource fields of `TaskInput` (verified against
/// the generated MSL): cameraSection @0, viewProjection @16, hizSize @80,
/// hizMipCount @88.
pub const FRAME_PARAMS_SIZE: u64 = 96;

pub struct MeshShaderRenderer {
    pub task_shader_bind_group: wgpu::BindGroup,
    /// Layout the task/mesh pipelines must be created with so the bind group
    /// above validates.
    pub task_shader_bind_group_layout: wgpu::BindGroupLayout,
    pub hiz_chain: HizChain,

    /// Set by the graph once the `depth_prepass` mesh pipeline exists.
    pub depth_pass_shader: Option<RenderPipeline>,
    /// Depth target of the prepass; the Hi-Z chain copies from this.
    pub depth_view: TextureAndView,

    pub previous_visibility: wgpu::Buffer,
    pub current_visibility: wgpu::Buffer,
    /// Rejected slot list (filled by the depth prepass task shader).
    pub rejected: wgpu::Buffer,
    /// Atomic counter for [`Self::rejected`].
    pub rejected_count: wgpu::Buffer,
    /// Per-frame constants (proj, camera section, Hi-Z metadata).
    pub frame_params: wgpu::Buffer,

    /// Largest per-section quad count, refreshed by the scene sync; sizes the
    /// payload-free mesh dispatch.
    pub max_quads: Option<u32>,

    chunk_buffer: Arc<BindableBuffer>,
    section_table: Arc<wgpu::Buffer>,
}

/// Bind group layout matching `TaskInput` in section_common.slang (field
/// order): the structured buffers get their own bindings, the scalar fields
/// land in a small default constant buffer, `prevSectionsCount` is its own
/// uniform. Shared by `MeshShaderRenderer` and the graph's mesh-pipeline path.
pub fn task_shader_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("task shader input"),
        entries: &[
            // 0: previousVisibility
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 1: currentVisibility (atomic writes from the occlusion task shader)
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 2: rejected
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 3: rejectedIndex (atomic counter)
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 4: sections
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 5: sectionQuads (the shared section buffer)
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 6: default constant buffer (cameraSection, viewProjection,
            // hizSize, hizMipCount)
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 7: hizChain (sampled 2D array)
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// Assembles the task shader bind group from its resources. Kept free-standing
/// so `new` can build it before the renderer struct exists.
#[allow(clippy::too_many_arguments)]
fn build_task_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    hiz_sampled_view: &wgpu::TextureView,
    previous_visibility: &wgpu::Buffer,
    current_visibility: &wgpu::Buffer,
    rejected: &wgpu::Buffer,
    rejected_count: &wgpu::Buffer,
    section_table: &wgpu::Buffer,
    chunk_buffer: &BindableBuffer,
    frame_params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("task shader input"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: previous_visibility.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: current_visibility.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rejected.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: rejected_count.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: section_table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: chunk_buffer.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: frame_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(hiz_sampled_view),
            },
        ],
    })
}

impl MeshShaderRenderer {
    pub fn new(wm: &WmRenderer, section_table: &SectionTable, chunk_buffer: Arc<BindableBuffer>) -> Self {
        let gpu = &wm.gpu;

        let depth_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh depth prepass"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = TextureAndView {
            view: depth_texture.create_view(&Default::default()),
            texture: depth_texture,
            format: wgpu::TextureFormat::Depth32Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        };

        let buffer = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            gpu.device
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | extra,
                    mapped_at_creation: false,
                })
        };

        let previous_visibility = buffer(
            "previous visibility",
            VISIBILITY_BUFFER_SIZE_BYTES,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let current_visibility = buffer(
            "current visibility",
            VISIBILITY_BUFFER_SIZE_BYTES,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let rejected = buffer(
            "rejected sections",
            MAX_SECTIONS as u64 * 4,
            wgpu::BufferUsages::COPY_SRC,
        );
        // Word 0 is the real rejected counter; words 1-3 are scratch used by
        // bring-up debug markers, and the demo readback copies all 16 bytes.
        let rejected_count = buffer(
            "rejected count",
            16,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let frame_params = buffer(
            "mesh frame params",
            FRAME_PARAMS_SIZE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC,
        );

        // Layout matching `TaskInput` (field order): the structured buffers get
        // their own bindings, the scalar fields land in a small default
        // constant buffer, `prevSectionsCount` is its own uniform.
        let mut hiz_chain = HizChain::new(gpu);
        hiz_chain.sync_size(gpu, &depth_view.texture);

        let task_shader_bind_group_layout = task_shader_bind_group_layout(&gpu.device);

        let task_shader_bind_group = build_task_bind_group(
            gpu,
            &task_shader_bind_group_layout,
            &hiz_chain.sampled_view,
            &previous_visibility,
            &current_visibility,
            &rejected,
            &rejected_count,
            section_table.buffer(),
            &chunk_buffer,
            &frame_params,
        );

        let renderer = Self {
            task_shader_bind_group,
            task_shader_bind_group_layout,
            hiz_chain,
            depth_pass_shader: None,
            depth_view,
            previous_visibility,
            current_visibility,
            rejected,
            rejected_count,
            frame_params,
            max_quads: None,
            chunk_buffer,
            section_table: Arc::clone(section_table.buffer()),
        };
        renderer
    }

    /// (Re)build the task shader bind group. Needed again whenever the Hi-Z
    /// chain texture is recreated (resize).
    fn rebuild_task_bind_group(&mut self, gpu: &Gpu) {
        self.task_shader_bind_group = build_task_bind_group(
            gpu,
            &self.task_shader_bind_group_layout,
            &self.hiz_chain.sampled_view,
            &self.previous_visibility,
            &self.current_visibility,
            &self.rejected,
            &self.rejected_count,
            &self.section_table,
            &self.chunk_buffer,
            &self.frame_params,
        );
    }

    /// Resize the depth prepass target (and thereby the Hi-Z chain).
    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        if self.depth_view.texture.width() == width && self.depth_view.texture.height() == height {
            return;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh depth prepass"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        self.depth_view = TextureAndView {
            texture,
            view,
            format: wgpu::TextureFormat::Depth32Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        self.hiz_chain.sync_size(gpu, &self.depth_view.texture);
        self.rebuild_task_bind_group(gpu);
    }

    /// Pack the per-frame constants (camera-relative section origin,
    /// view-projection, Hi-Z metadata) into the uniform the task/mesh shaders
    /// read. Call once per frame, before any mesh-task draw.
    pub fn write_frame_params(
        &self,
        queue: &wgpu::Queue,
        proj: Mat4,
        camera_section: IVec2,
        groups_per_section: u32,
    ) {
        // Layout verified against slang's generated MSL: cameraSection @0,
        // viewProjection @16, hizSize @80, hizMipCount @88,
        // meshGroupsPerSection @92.
        let mut params = [0u8; FRAME_PARAMS_SIZE as usize];
        let camera = [
            camera_section.x as f32 * 16.0,
            0.0,
            camera_section.y as f32 * 16.0,
        ];
        params[0..12].copy_from_slice(bytemuck::bytes_of(&camera));
        // Metal's generated multiply is `v * matrix(...)`: with the vector on
        // the left, the cbuffer must hold the matrix COLUMN-major so the
        // whole expression equals the logical M * v (slang builds the MSL
        // matrix from data[k][0] scalars, transposing column-major storage).
        params[16..80].copy_from_slice(bytemuck::bytes_of(&proj.to_cols_array()));
        let size = self.hiz_chain.depth_size;
        params[80..84].copy_from_slice(&size.x.to_le_bytes());
        params[84..88].copy_from_slice(&size.y.to_le_bytes());
        params[88..92].copy_from_slice(&self.hiz_chain.mip_count.to_le_bytes());
        params[92..96].copy_from_slice(&groups_per_section.to_le_bytes());
        queue.write_buffer(&self.frame_params, 0, &params);
    }

    /// Point the Hi-Z chain at an externally-rendered depth texture (the graph
    /// renders the depth prepass into the scene's depth texture, not into
    /// [`Self::depth_view`]). Call each frame before [`Self::build_hiz`];
    /// rebuilds the task bind group if the chain texture was recreated.
    pub fn sync_hiz_to(&mut self, gpu: &Gpu, depth_texture: &wgpu::Texture) {
        if self.hiz_chain.sync_size(gpu, depth_texture) {
            self.rebuild_task_bind_group(gpu);
        }
    }

    /// Force the Hi-Z copy source to a (possibly recreated) depth texture even
    /// when its dimensions are unchanged. Needed after
    /// `Scene::resize_depth_texture`, which destroys the old texture object.
    pub fn refresh_hiz_source(&mut self, gpu: &Gpu, depth_texture: &wgpu::Texture) {
        self.hiz_chain.copy_bind_group = None;
        if self.hiz_chain.sync_size(gpu, depth_texture) {
            self.rebuild_task_bind_group(gpu);
        }
    }

    /// Rebuild the Hi-Z chain from the depth texture passed to
    /// [`Self::sync_hiz_to`]. Call between the depth prepass and the occlusion
    /// pass.
    pub fn build_hiz(&self, gpu: &Gpu, encoder: &mut CommandEncoder) {
        self.hiz_chain.build_hiz_pyramid(gpu, encoder);
    }

    /// Zero the rejected-section counter. Call at the start of the frame,
    /// before the depth prepass.
    pub fn clear_rejected(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.rejected_count, 0, &0u32.to_le_bytes());
    }

    /// Copy this frame's visibility to the previous-frame buffer and clear the
    /// current one, ready for the next occlusion pass. Call after the
    /// occlusion pass.
    pub fn finish_frame(&self, encoder: &mut CommandEncoder) {
        encoder.copy_buffer_to_buffer(
            &self.current_visibility,
            0,
            &self.previous_visibility,
            0,
            VISIBILITY_BUFFER_SIZE_BYTES,
        );
        encoder.clear_buffer(
            &self.current_visibility,
            0,
            Some(VISIBILITY_BUFFER_SIZE_BYTES),
        );
    }

    /// The depth prepass: redraw last frame's visible sections with the new
    /// projection (task shader rejects the no-longer-visible ones), then build
    /// the Hi-Z chain, then swap the visibility buffers.
    ///
    /// The occlusion pass must run after this (it writes `current_visibility`
    /// fresh for the next frame) and before the next call.
    pub fn depth_pass(
        &mut self,
        gpu: &Gpu,
        command_encoder: &mut CommandEncoder,
        render_pipeline: &RenderPipeline,
        proj: Mat4,
        camera_section: IVec2,
        section_count: u32,
    ) {
        let groups_per_section = self.max_quads.unwrap_or(0).div_ceil(32).max(1);
        self.write_frame_params(&gpu.queue, proj, camera_section, groups_per_section);
        gpu.queue
            .write_buffer(&self.rejected_count, 0, &0u32.to_le_bytes());

        // Keep the chain in sync with the prepass target (rebuilds on resize).
        if self.hiz_chain.sync_size(gpu, &self.depth_view.texture) {
            self.rebuild_task_bind_group(gpu);
        }

        let mut depth_render_pass = command_encoder.begin_render_pass(
            &wgpu::RenderPassDescriptor {
                label: Some("Old visibility pass + section rejection"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view.view,
                    depth_ops: Some(Default::default()),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            },
        );

        depth_render_pass.set_pipeline(render_pipeline);
        depth_render_pass
            .set_bind_group(0, &self.task_shader_bind_group, &[]);
        depth_render_pass.draw_mesh_tasks(section_count, 1, 1);

        drop(depth_render_pass);

        self.hiz_chain.build_hiz_pyramid(gpu, command_encoder);

        command_encoder.copy_buffer_to_buffer(
            &self.current_visibility,
            0,
            &self.previous_visibility,
            0,
            VISIBILITY_BUFFER_SIZE_BYTES,
        );

        

        command_encoder.clear_buffer(
            &self.current_visibility,
            0,
            Some(VISIBILITY_BUFFER_SIZE_BYTES),
        );
    }
}
