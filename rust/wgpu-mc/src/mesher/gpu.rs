//! rust-gpu host backend. Read back counts, then emit/copy device geometry.
use super::{
    BlockMesher, BlockModels, ChunkMeshInput, GpuLayerGeometry, MeshGeometry, MeshedSection,
};
use crate::Gpu;
use crate::mc::BlockManager;
use crate::mc::chunk::LayerSizes;
use glam::IVec3;
use std::borrow::Cow;
use std::sync::{Arc, mpsc};
use wgpu::util::DeviceExt;

struct GpuModels {
    source: Arc<BlockModels>,
    models: wgpu::Buffer,
    faces: wgpu::Buffer,
    fluid_visuals: wgpu::Buffer,
}

/// One section inside a batch.
struct BatchJob {
    pos: IVec3,
    request: u64,
    manager: Arc<BlockManager>,
}

/// A whole batch of sections uploaded and dispatched together. Counts for all
/// jobs are read back once; emission and copies are then a single submit.
struct PendingBatch {
    jobs: Vec<BatchJob>,
    tables: Arc<GpuModels>,
    sections: wgpu::Buffer,
    tints: wgpu::Buffer,
    layer_counters: wgpu::Buffer,
    staging: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

const BATCH_SIZE: usize = 16;
const MAX_IN_FLIGHT: usize = 8;
const LAYER_COUNTER_BYTES: usize = std::mem::size_of::<super::LayerCounter>();
const TINTS_PER_SECTION: usize = super::BLOCK_COUNT * 7;

pub struct GpuBlockMesher {
    layout: wgpu::BindGroupLayout,
    count_pipeline: wgpu::ComputePipeline,
    mesh_pipeline: wgpu::ComputePipeline,
    tables: Option<Arc<GpuModels>>,
    queue: std::collections::VecDeque<(u64, ChunkMeshInput)>,
    pending: Vec<PendingBatch>,
    layer_count: u32,
    /// The count bind group only touches bindings 0..3 and 6; these keep the
    /// unused storage slots valid without allocating them for every batch.
    dummy_vertex: wgpu::Buffer,
    dummy_index: wgpu::Buffer,
    dummy_params: wgpu::Buffer,
}

impl GpuBlockMesher {
    pub fn new(device: &wgpu::Device) -> Self {
        let wgsl = block_shader_source();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("block mesher"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl)),
        });
        let entries = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: !matches!(binding, 4..=6),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("block mesher"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("block mesher"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            count_pipeline: pipeline("engine_count"),
            mesh_pipeline: pipeline("engine_mesh"),
            layout,
            tables: None,
            queue: Default::default(),
            pending: Vec::new(),
            layer_count: super::RENDER_LAYER_COUNT as u32,
            dummy_vertex: storage(device, "unused vertices", &[0; 16]),
            dummy_index: storage(device, "unused indices", &[0; 16]),
            dummy_params: storage(device, "unused params", &[0; 48]),
        }
    }

    fn bind(&self, device: &wgpu::Device, buffers: [&wgpu::Buffer; 9]) -> wgpu::BindGroup {
        let entries = buffers
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("block mesh job"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    fn tables_for(&mut self, device: &wgpu::Device, models: &Arc<BlockModels>) -> Arc<GpuModels> {
        if self
            .tables
            .as_ref()
            .is_none_or(|tables| !Arc::ptr_eq(&tables.source, models))
        {
            let model_data = models
                .models
                .iter()
                .map(|m| [m.face_start, m.face_count, m.cull_mask, m._pad])
                .collect::<Vec<_>>();
            let face_data = models
                .faces
                .iter()
                .map(|f| [f.w0, f.w1, f.w2, f.w3])
                .collect::<Vec<_>>();
            let fluid_data = models
                .fluid_visuals
                .iter()
                .map(|v| {
                    [
                        v.still_layer,
                        v.flowing_layer,
                        v.overlay_layer,
                        v.render_layer,
                        v.flags,
                        v.still_width,
                        v.still_height,
                        v.flowing_width,
                        v.flowing_height,
                        v.overlay_width,
                        v.overlay_height,
                        v._pad,
                    ]
                })
                .collect::<Vec<_>>();
            self.tables = Some(Arc::new(GpuModels {
                source: models.clone(),
                models: storage(device, "block models", bytemuck::cast_slice(&model_data)),
                faces: storage(device, "block faces", bytemuck::cast_slice(&face_data)),
                fluid_visuals: storage(
                    device,
                    "fluid visuals",
                    bytemuck::cast_slice(&fluid_data),
                ),
            }));
        }
        self.tables.as_ref().unwrap().clone()
    }

    fn submit_batch(&mut self, gpu: &Gpu, jobs: Vec<(u64, ChunkMeshInput)>) {
        let device = &gpu.device;
        let tables = self.tables_for(device, &jobs[0].1.models);

        let mut halo = Vec::with_capacity(jobs.len() * super::HALO_WORDS);
        let mut tints = Vec::with_capacity(jobs.len() * TINTS_PER_SECTION);
        let mut batch_jobs = Vec::with_capacity(jobs.len());
        for (request, input) in jobs {
            halo.extend_from_slice(input.halo_words());
            tints.extend_from_slice(input.tints());
            batch_jobs.push(BatchJob {
                pos: input.pos,
                request,
                manager: input.manager,
            });
        }
        // Interleaved (state, light) u32 words, exactly the rust-gpu storage
        // layout. One halo per section replaces the old 3x3x3 section grid.
        let sections = storage(device, "section halo batch", bytemuck::cast_slice(&halo));
        let tints = storage(device, "block tints batch", bytemuck::cast_slice(&tints));

        let layer_count = self.layer_count as usize;
        let counter_bytes = (batch_jobs.len() * layer_count * LAYER_COUNTER_BYTES) as u64;
        let layer_counters = buffer(
            device,
            "mesh layer counters",
            counter_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let staging = buffer(
            device,
            "mesh counter readback",
            counter_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let bind = self.bind(
            device,
            [
                &sections,
                &tables.models,
                &tables.faces,
                &tints,
                &self.dummy_vertex,
                &self.dummy_index,
                &layer_counters,
                &self.dummy_params,
                &tables.fluid_visuals,
            ],
        );
        let job_count = batch_jobs.len() as u32;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&layer_counters, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.count_pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(64, layer_count as u32, job_count);
        }
        encoder.copy_buffer_to_buffer(&layer_counters, 0, &staging, 0, counter_bytes);
        gpu.queue.submit(Some(encoder.finish()));
        let (sender, ready) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.pending.push(PendingBatch {
            jobs: batch_jobs,
            tables,
            sections,
            tints,
            layer_counters,
            staging,
            ready,
        });
    }
}

impl BlockMesher for GpuBlockMesher {
    fn pending(&self) -> usize {
        self.pending.len() + self.queue.len().div_ceil(BATCH_SIZE)
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.queue.clear();
    }

    fn mesh_section(&mut self, _gpu: &Gpu, request: u64, input: ChunkMeshInput) {
        self.queue.push_back((request, input));
    }

    fn flush(&mut self, gpu: &Gpu) {
        while self.pending.len() < MAX_IN_FLIGHT && !self.queue.is_empty() {
            let take = self.queue.len().min(BATCH_SIZE);
            let jobs = self.queue.drain(..take).collect::<Vec<_>>();
            self.submit_batch(gpu, jobs);
        }
    }

    fn collect(&mut self, gpu: &Gpu) -> Vec<MeshedSection> {
        let mut completed = Vec::new();
        let mut index = 0;
        while index < self.pending.len() {
            match self.pending[index].ready.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(mpsc::TryRecvError::Disconnected) => panic!("mesh count callback dropped"),
                Ok(result) => result.expect("failed to map mesh counts"),
            }
            let batch = self.pending.swap_remove(index);
            let jobs = batch.jobs.len();
            let layer_count = self.layer_count as usize;
            let data = batch
                .staging
                .slice(..)
                .get_mapped_range()
                .expect("mesh counters not mapped");

            let mut job_faces = vec![vec![0u32; layer_count]; jobs];
            let mut job_layers = vec![[LayerSizes::default(); 3]; jobs];
            for job in 0..jobs {
                for layer in 0..layer_count {
                    let offset = (job * layer_count + layer) * LAYER_COUNTER_BYTES;
                    let counter = super::LayerCounter::from_words([
                        u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()),
                        u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap()),
                        u32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap()),
                        u32::from_le_bytes(data[offset + 12..offset + 16].try_into().unwrap()),
                    ]);
                    let faces = counter.face;
                    job_faces[job][layer] = faces;
                    if layer < job_layers[job].len() {
                        job_layers[job][layer] = LayerSizes {
                            vertex_bytes: faces * 64,
                            index_bytes: faces * 24,
                        };
                    }
                }
            }
            drop(data);
            batch.staging.unmap();

            let mut vertex_words = 0u32;
            let mut index_count = 0u32;
            let mut params = vec![0u32; jobs * layer_count * 4];
            for job in 0..jobs {
                for layer in 0..layer_count {
                    let faces = job_faces[job][layer];
                    let param = (job * layer_count + layer) * 4;
                    params[param..param + 4].copy_from_slice(&[
                        vertex_words,
                        index_count,
                        faces * 4,
                        faces * 6,
                    ]);
                    vertex_words += faces * 16;
                    index_count += faces * 6;
                }
            }

            let vertices = buffer(
                &gpu.device,
                "meshed vertices batch",
                (vertex_words as u64 * 4).max(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let indices = buffer(
                &gpu.device,
                "meshed indices batch",
                (index_count as u64 * 4).max(4),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );

            if index_count != 0 {
                let params_buffer = storage(
                    &gpu.device,
                    "mesh layer ranges batch",
                    bytemuck::cast_slice(&params),
                );
                let bind = self.bind(
                    &gpu.device,
                    [
                        &batch.sections,
                        &batch.tables.models,
                        &batch.tables.faces,
                        &batch.tints,
                        &vertices,
                        &indices,
                        &batch.layer_counters,
                        &params_buffer,
                        &batch.tables.fluid_visuals,
                    ],
                );
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&batch.layer_counters, 0, None);
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.mesh_pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(64, layer_count as u32, jobs as u32);
                }
                gpu.queue.submit(Some(encoder.finish()));
            }

            for (job_index, job) in batch.jobs.into_iter().enumerate() {
                let layers = (0..layer_count)
                    .map(|layer| {
                        let param = (job_index * layer_count + layer) * 4;
                        GpuLayerGeometry {
                            vertices: vertices.clone(),
                            indices: indices.clone(),
                            vertex_offset: params[param] as u64 * 4,
                            index_offset: params[param + 1] as u64 * 4,
                        }
                    })
                    .collect();
                completed.push(MeshedSection {
                    pos: job.pos,
                    request: job.request,
                    manager: job.manager,
                    layers: job_layers[job_index],
                    geometry: MeshGeometry::Gpu { layers },
                });
            }
        }
        completed
    }
}

pub(crate) fn block_shader_source() -> String {
    let spv = include_bytes!(env!("mesher_gpu.spv"));
    let module =
        naga::front::spv::parse_u8_slice(spv, &Default::default()).expect("invalid mesher SPIR-V");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("invalid mesher module");
    naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::EXPLICIT_TYPES,
    )
    .expect("cannot translate mesher to WGSL")
}

pub(super) fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    assert!(
        size <= device.limits().max_storage_buffer_binding_size,
        "{label} exceeds GPU storage binding limit"
    );
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    assert!(
        contents.len() as u64 <= device.limits().max_storage_buffer_binding_size,
        "{label} exceeds GPU storage binding limit"
    );
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: if contents.is_empty() {
            &[0; 16]
        } else {
            contents
        },
        usage: wgpu::BufferUsages::STORAGE,
    })
}
