//! Experimental GPU-side section meshing.
//!
//! This module is intentionally independent of the Minecraft bridge. It takes
//! decoded section data plus a small block-state table and produces packed quads,
//! per-layer counters, and indirect draw commands. The demo/example in
//! `examples/gpu_mesh_smoke.rs` is the intended entry point.
//!
//! What this prototype does:
//! - Fixed-size section slots (block ids + packed light) in one storage buffer.
//! - A `SectionMeta` table with a resolved 3x3x3 neighbour grid.
//! - A full-cube-only meshing compute pass with one workgroup-local quad staging
//!   buffer and one global `atomicAdd` per workgroup per layer.
//! - A finalize pass that writes 16-byte non-indexed indirect commands and resets
//!   counters.
//! - A render shader that expands six vertices per quad; no vertex/index buffers.
//!
//! What it deliberately does not do yet:
//! - Non-cube models, texture sampling, per-section frustum culling, mesh shaders,
//!   and CPU/GPU cross-checking of the mesh output.

pub mod layout;
pub mod store;

use std::borrow::Cow;
use std::mem::size_of;
use std::sync::mpsc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoder, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor, Device,
    PipelineLayoutDescriptor, Queue, RenderPass, RenderPipeline, RenderPipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, TextureFormat,
};

pub use layout::{
    BlockEntry, DrawIndirect, LAYER_COUNT, MAX_QUADS_PER_WORKGROUP, MeshParams, QUAD_WORDS,
    SECTION_BLOCKS, SLOT_WORDS, WORKGROUPS_PER_SECTION, block_index, pack_light, pack_rgb,
};
pub use store::{CpuSection, GpuSectionStore, SectionSnapshot};

const MESH_SHADER: &str = include_str!("shaders/mesh.wgsl");
const FINALIZE_SHADER: &str = include_str!("shaders/finalize.wgsl");
const QUAD_EXPAND_SHADER: &str = include_str!("shaders/quad_expand.wgsl");

/// All three shaders, for the naga validation test.
pub const SHADERS: [(&str, &str); 3] = [
    ("mesh.wgsl", MESH_SHADER),
    ("finalize.wgsl", FINALIZE_SHADER),
    ("quad_expand.wgsl", QUAD_EXPAND_SHADER),
];

/// Texture-array layers used by the prototype. The table is immutable after
/// construction; the engine can rebuild it when the block registry changes.
pub struct GpuBlockTable {
    buffer: Buffer,
    len: usize,
}

impl GpuBlockTable {
    pub fn new(device: &Device, entries: &[BlockEntry]) -> Self {
        let entries: Cow<'_, [BlockEntry]> = if entries.is_empty() {
            Cow::Owned(vec![BlockEntry::air()])
        } else {
            Cow::Borrowed(entries)
        };
        let buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("gpu_mesh block table"),
            contents: bytemuck::cast_slice(entries.as_ref()),
            usage: BufferUsages::STORAGE,
        });
        Self {
            buffer,
            len: entries.len(),
        }
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// GPU resources and the CPU-side section mirror for one mesher instance.
#[derive(Clone, Debug)]
pub struct GpuMeshConfig {
    /// Quads reserved per layer. Solid, cutout, and transparent share the same
    /// capacity. The total storage buffer is
    /// `3 * quads_per_layer * 6 * 4` bytes.
    pub quads_per_layer: u32,
    pub color_format: TextureFormat,
    /// When set, the smoke render pipeline expects this depth format.
    pub depth_format: Option<TextureFormat>,
}

impl Default for GpuMeshConfig {
    fn default() -> Self {
        Self {
            quads_per_layer: 16 * 1024,
            color_format: TextureFormat::Rgba8Unorm,
            depth_format: None,
        }
    }
}

/// The 64-byte camera uniform used by `quad_expand.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
}

impl Default for CameraUniform {
    fn default() -> Self {
        Self {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        }
    }
}

pub struct GpuMesher {
    store: GpuSectionStore,
    block_table: GpuBlockTable,
    config: GpuMeshConfig,

    quads: Buffer,
    active: Buffer,
    params: Buffer,
    _counters: Buffer,
    commands: Buffer,
    indirect: Buffer,
    camera: Buffer,

    mesh_pipeline: ComputePipeline,
    finalize_pipeline: ComputePipeline,
    render_pipeline: RenderPipeline,

    compute_bind_group: BindGroup,
    finalize_bind_group: BindGroup,
    render_bind_group: BindGroup,
}

impl GpuMesher {
    pub fn new(
        device: &Device,
        store: GpuSectionStore,
        block_table: GpuBlockTable,
        config: GpuMeshConfig,
    ) -> Result<Self> {
        validate_config(device, &store, &config)?;

        let quad_words = (LAYER_COUNT as u64) * config.quads_per_layer as u64 * QUAD_WORDS as u64;
        let quad_bytes = quad_words * 4;
        let active_bytes = store.capacity() as u64 * 4;
        let command_bytes = LAYER_COUNT as u64 * size_of::<DrawIndirect>() as u64;

        let quads = create_storage_buffer(
            device,
            "gpu_mesh quad arena",
            quad_bytes,
            BufferUsages::STORAGE,
        );
        let active = create_storage_buffer(
            device,
            "gpu_mesh active sections",
            active_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh params"),
            size: size_of::<MeshParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counters = create_storage_buffer(
            device,
            "gpu_mesh layer counters",
            4 * LAYER_COUNT as u64,
            BufferUsages::STORAGE,
        );
        let commands = create_storage_buffer(
            device,
            "gpu_mesh indirect commands",
            command_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let indirect = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh indirect draws"),
            size: command_bytes,
            usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let camera = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("gpu_mesh camera"),
            contents: bytemuck::bytes_of(&CameraUniform::default()),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let mesh_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("gpu_mesh mesh.wgsl"),
            source: ShaderSource::Wgsl(Cow::Borrowed(MESH_SHADER)),
        });
        let finalize_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("gpu_mesh finalize.wgsl"),
            source: ShaderSource::Wgsl(Cow::Borrowed(FINALIZE_SHADER)),
        });
        let expand_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("gpu_mesh quad_expand.wgsl"),
            source: ShaderSource::Wgsl(Cow::Borrowed(QUAD_EXPAND_SHADER)),
        });

        let compute_bgl = create_compute_bgl(device);
        let finalize_bgl = create_finalize_bgl(device);
        let render_bgl = create_render_bgl(device);

        let compute_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("gpu_mesh compute layout"),
            bind_group_layouts: &[Some(&compute_bgl)],
            immediate_size: 0,
        });
        let finalize_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("gpu_mesh finalize layout"),
            bind_group_layouts: &[Some(&finalize_bgl)],
            immediate_size: 0,
        });
        let render_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("gpu_mesh render layout"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });

        let mesh_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("gpu_mesh mesh"),
            layout: Some(&compute_layout),
            module: &mesh_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("gpu_mesh finalize"),
            layout: Some(&finalize_layout),
            module: &finalize_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("gpu_mesh quad expand"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &expand_module,
                entry_point: Some("vert"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // The prototype emits quads from both sides of a full cube face
                // and does not yet guarantee winding; culling is left off.
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: Default::default(),
                conservative: false,
            },
            depth_stencil: config.depth_format.map(|format| wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &expand_module,
                entry_point: Some("frag"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let compute_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("gpu_mesh compute"),
            layout: &compute_bgl,
            entries: &[
                bind_entry(0, store.sections_buffer()),
                bind_entry(1, store.meta_buffer()),
                bind_entry(2, block_table.buffer()),
                bind_entry(3, &active),
                bind_entry(4, &params),
                bind_entry(5, &quads),
                bind_entry(6, &counters),
            ],
        });
        let finalize_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("gpu_mesh finalize"),
            layout: &finalize_bgl,
            entries: &[
                bind_entry(0, &params),
                bind_entry(1, &counters),
                bind_entry(2, &commands),
            ],
        });
        let render_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("gpu_mesh render"),
            layout: &render_bgl,
            entries: &[
                bind_entry(0, &quads),
                bind_entry(1, store.origins_buffer()),
                bind_entry(2, &camera),
            ],
        });

        Ok(Self {
            store,
            block_table,
            config,
            quads,
            active,
            params,
            _counters: counters,
            commands,
            indirect,
            camera,
            mesh_pipeline,
            finalize_pipeline,
            render_pipeline,
            compute_bind_group,
            finalize_bind_group,
            render_bind_group,
        })
    }

    /// Upload the active slot list and uniform parameters. Called by
    /// [`Self::record_mesh`], but exposed separately for inspection.
    pub fn prepare(&self, queue: &Queue) -> u32 {
        let slots = self.store.active_slots();
        let active_count = slots.len().min(self.store.capacity() as usize) as u32;
        if active_count > 0 {
            queue.write_buffer(
                &self.active,
                0,
                bytemuck::cast_slice(&slots[..active_count as usize]),
            );
        }
        let params = MeshParams {
            active_count,
            section_capacity: self.store.capacity(),
            quad_capacity: self.config.quads_per_layer,
            layer_count: LAYER_COUNT,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        active_count
    }

    /// Record the meshing pass, finalize pass, and the storage-to-indirect copy.
    pub fn record_mesh(&self, encoder: &mut CommandEncoder, queue: &Queue) {
        let active_count = self.prepare(queue);

        if active_count > 0 {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gpu_mesh mesh"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(0, &self.compute_bind_group, &[]);
            // x = tiles, y = active sections, z = layers.
            pass.dispatch_workgroups(WORKGROUPS_PER_SECTION, active_count, LAYER_COUNT);
        }

        // Separate pass: a global barrier is required before finalization can
        // read the counters that every meshing workgroup incremented.
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gpu_mesh finalize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.finalize_pipeline);
            pass.set_bind_group(0, &self.finalize_bind_group, &[]);
            pass.dispatch_workgroups(LAYER_COUNT, 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.commands,
            0,
            &self.indirect,
            0,
            LAYER_COUNT as u64 * size_of::<DrawIndirect>() as u64,
        );
    }

    /// Record one indirect draw per layer. Empty layers have vertex_count 0.
    pub fn record_draws(&self, pass: &mut RenderPass<'_>) {
        pass.set_pipeline(&self.render_pipeline);
        pass.set_bind_group(0, &self.render_bind_group, &[]);
        for layer in 0..LAYER_COUNT {
            pass.draw_indirect(
                &self.indirect,
                layer as u64 * size_of::<DrawIndirect>() as u64,
            );
        }
    }

    pub fn update_camera(&self, queue: &Queue, view_proj: [[f32; 4]; 4]) {
        let camera = CameraUniform { view_proj };
        queue.write_buffer(&self.camera, 0, bytemuck::bytes_of(&camera));
    }

    /// Read back the generated commands. This is a diagnostic helper and is not
    /// part of a normal frame.
    pub fn read_commands(&self, device: &Device, queue: &Queue) -> Result<[DrawIndirect; 3]> {
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh command readback"),
            size: LAYER_COUNT as u64 * size_of::<DrawIndirect>() as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.commands,
            0,
            &staging,
            0,
            LAYER_COUNT as u64 * size_of::<DrawIndirect>() as u64,
        );
        queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;

        let mapped = slice
            .get_mapped_range()
            .expect("command readback buffer was not mapped");
        let commands: &[DrawIndirect] = bytemuck::cast_slice(&mapped);
        let mut result = [DrawIndirect::default(); 3];
        result.copy_from_slice(&commands[..3]);
        drop(mapped);
        staging.unmap();
        Ok(result)
    }

    pub fn store(&self) -> &GpuSectionStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut GpuSectionStore {
        &mut self.store
    }

    pub fn block_table(&self) -> &GpuBlockTable {
        &self.block_table
    }

    pub fn config(&self) -> &GpuMeshConfig {
        &self.config
    }

    pub fn quads_buffer(&self) -> &Buffer {
        &self.quads
    }

    pub fn command_buffer(&self) -> &Buffer {
        &self.commands
    }

    pub fn indirect_buffer(&self) -> &Buffer {
        &self.indirect
    }

    pub fn camera_buffer(&self) -> &Buffer {
        &self.camera
    }

    pub fn render_pipeline(&self) -> &RenderPipeline {
        &self.render_pipeline
    }
}

fn validate_config(device: &Device, store: &GpuSectionStore, config: &GpuMeshConfig) -> Result<()> {
    if config.quads_per_layer == 0 {
        bail!("quads_per_layer must be greater than zero");
    }
    if store.capacity() > 65_535 {
        bail!(
            "prototype dispatch uses the workgroup y dimension for sections; capacity {} \
             exceeds 65535",
            store.capacity()
        );
    }

    let quad_bytes = LAYER_COUNT as u64 * config.quads_per_layer as u64 * QUAD_WORDS as u64 * 4;
    let max_storage = device.limits().max_storage_buffer_binding_size;
    if quad_bytes > max_storage {
        bail!("quad arena needs {quad_bytes} bytes, but max storage binding is {max_storage}");
    }
    if quad_bytes > device.limits().max_buffer_size {
        bail!(
            "quad arena needs {quad_bytes} bytes, but max buffer size is {}",
            device.limits().max_buffer_size
        );
    }
    if config.quads_per_layer > u32::MAX / 6 {
        bail!("quads_per_layer is too large for vertex_count");
    }
    Ok(())
}

fn create_storage_buffer(
    device: &Device,
    label: &str,
    size: u64,
    extra_usage: BufferUsages,
) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | extra_usage,
        mapped_at_creation: false,
    })
}

fn bind_entry(binding: u32, buffer: &Buffer) -> BindGroupEntry<'_> {
    BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn storage_entry(binding: u32, visibility: ShaderStages, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_compute_bgl(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("gpu_mesh compute bind group layout"),
        entries: &[
            storage_entry(0, ShaderStages::COMPUTE, true),
            storage_entry(1, ShaderStages::COMPUTE, true),
            storage_entry(2, ShaderStages::COMPUTE, true),
            storage_entry(3, ShaderStages::COMPUTE, true),
            uniform_entry(4, ShaderStages::COMPUTE),
            storage_entry(5, ShaderStages::COMPUTE, false),
            storage_entry(6, ShaderStages::COMPUTE, false),
        ],
    })
}

fn create_finalize_bgl(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("gpu_mesh finalize bind group layout"),
        entries: &[
            uniform_entry(0, ShaderStages::COMPUTE),
            storage_entry(1, ShaderStages::COMPUTE, false),
            storage_entry(2, ShaderStages::COMPUTE, false),
        ],
    })
}

fn create_render_bgl(device: &Device) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("gpu_mesh render bind group layout"),
        entries: &[
            storage_entry(0, ShaderStages::VERTEX, true),
            storage_entry(1, ShaderStages::VERTEX, true),
            uniform_entry(2, ShaderStages::VERTEX),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_parse_and_validate_with_naga() {
        for (name, source) in SHADERS {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name} parse failed: {error:?}"));
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("{name} validation failed: {error:?}"));
        }
    }
}
