//! rust-gpu host backend. Read back counts, then emit/copy device geometry.
use super::{BlockMesher, BlockModels, ChunkMeshInput, MeshGeometry, MeshedSection};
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
}
struct PendingMesh {
    pos: IVec3,
    request: u64,
    manager: Arc<BlockManager>,
    tables: Arc<GpuModels>,
    sections: wgpu::Buffer,
    tints: wgpu::Buffer,
    counters: wgpu::Buffer,
    staging: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

pub struct GpuBlockMesher {
    layout: wgpu::BindGroupLayout,
    count_pipeline: wgpu::ComputePipeline,
    mesh_pipeline: wgpu::ComputePipeline,
    tables: Option<Arc<GpuModels>>,
    pending: Vec<PendingMesh>,
}

impl GpuBlockMesher {
    pub fn new(device: &wgpu::Device) -> Self {
        let wgsl = block_shader_source();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("block mesher"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl)),
        });
        let entries = (0..8)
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
            pending: Vec::new(),
        }
    }

    fn bind(&self, device: &wgpu::Device, buffers: [&wgpu::Buffer; 8]) -> wgpu::BindGroup {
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
}

impl BlockMesher for GpuBlockMesher {
    fn pending(&self) -> usize {
        self.pending.len()
    }

    fn clear(&mut self) {
        self.pending.clear();
    }

    fn mesh_section(&mut self, gpu: &Gpu, request: u64, input: ChunkMeshInput) {
        let device = &gpu.device;
        if self
            .tables
            .as_ref()
            .is_none_or(|tables| !Arc::ptr_eq(&tables.source, &input.models))
        {
            let models = input
                .models
                .models
                .iter()
                .map(|m| [m.face_start, m.face_count, m.cull_mask, m._pad])
                .collect::<Vec<_>>();
            let faces = input
                .models
                .faces
                .iter()
                .map(|f| [f.w0, f.w1, f.w2, f.w3])
                .collect::<Vec<_>>();
            self.tables = Some(Arc::new(GpuModels {
                source: input.models.clone(),
                models: storage(device, "block models", bytemuck::cast_slice(&models)),
                faces: storage(device, "block faces", bytemuck::cast_slice(&faces)),
            }));
        }
        let tables = self.tables.as_ref().unwrap().clone();
        let sections = input.sections();
        // SectionInput is repr(C), contains only initialized u32 scalars and
        // arrays, and has no padding. Its layout is the rust-gpu storage ABI.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                sections.as_ptr().cast::<u8>(),
                std::mem::size_of_val(sections.as_slice()),
            )
        };
        let sections = storage(device, "chunk neighbourhood", bytes);
        let tints = storage(device, "block tints", bytemuck::cast_slice(&input.tints));
        let counters = buffer(
            device,
            "mesh counts",
            48,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let staging = buffer(
            device,
            "mesh count readback",
            48,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        // All bindings are present in the explicit layout, even for the count
        // entry point where geometry and tint buffers are unused.
        let dummy_vertex = storage(device, "unused vertices", &[0; 16]);
        let dummy_index = storage(device, "unused indices", &[0; 16]);
        let params = storage(device, "unused params", &[0; 48]);
        let bind = self.bind(
            device,
            [
                &sections,
                &tables.models,
                &tables.faces,
                &tints,
                &dummy_vertex,
                &dummy_index,
                &counters,
                &params,
            ],
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&counters, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.count_pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(64, 3, 1);
        }
        encoder.copy_buffer_to_buffer(&counters, 0, &staging, 0, 48);
        gpu.queue.submit(Some(encoder.finish()));
        let (sender, ready) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.pending.push(PendingMesh {
            pos: input.pos,
            request,
            manager: input.manager,
            tables,
            sections,
            tints,
            counters,
            staging,
            ready,
        });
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
            let job = self.pending.swap_remove(index);
            let data = job
                .staging
                .slice(..)
                .get_mapped_range()
                .expect("mesh counts not mapped");
            let mut params = [0u32; 12];
            let mut layers = [LayerSizes::default(); 3];
            let (mut vertex_words, mut indices) = (0u32, 0u32);
            for layer in 0..3 {
                let offset = (layer * 4 + shared_mesh::COUNTER_FACE) * 4;
                let faces = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
                params[layer * 4..layer * 4 + 4].copy_from_slice(&[
                    vertex_words,
                    indices,
                    faces * 4,
                    faces * 6,
                ]);
                layers[layer] = LayerSizes {
                    vertex_bytes: faces * 64,
                    index_bytes: faces * 24,
                };
                vertex_words += faces * 16;
                indices += faces * 6;
            }
            drop(data);
            job.staging.unmap();
            let vertices = buffer(
                &gpu.device,
                "meshed vertices",
                vertex_words as u64 * 4,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let index_buffer = buffer(
                &gpu.device,
                "meshed indices",
                indices as u64 * 4,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            if indices != 0 {
                let params = storage(
                    &gpu.device,
                    "mesh layer ranges",
                    bytemuck::cast_slice(&params),
                );
                let bind = self.bind(
                    &gpu.device,
                    [
                        &job.sections,
                        &job.tables.models,
                        &job.tables.faces,
                        &job.tints,
                        &vertices,
                        &index_buffer,
                        &job.counters,
                        &params,
                    ],
                );
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&job.counters, 0, None);
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.mesh_pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(64, 3, 1);
                }
                gpu.queue.submit(Some(encoder.finish()));
            }
            completed.push(MeshedSection {
                pos: job.pos,
                request: job.request,
                manager: job.manager,
                layers,
                geometry: MeshGeometry::Gpu {
                    vertices,
                    indices: index_buffer,
                },
            });
        }
        completed
    }
}

pub(super) fn block_shader_source() -> String {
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
