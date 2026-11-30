//! Reusable batched GPU mesher for the interactive demo.
//!
//! This uses the same `main_batch` entry point and SPIR-V module as the stress
//! harness. On macOS the module is translated to WGSL with naga; wgpu's Vulkan
//! backend could take SPIR-V directly, but WGSL works on both.

use std::borrow::Cow;

use shared_mesh::{
    COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX, MAX_INDICES, MAX_VERTEX_WORDS,
    ModelTable, SectionInput,
};
use wgpu::util::DeviceExt;

pub struct SectionGpuMesh {
    pub vertices: Vec<[u32; 4]>,
    pub indices: Vec<u32>,
    pub overflow: bool,
}

pub struct BatchMesher {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    section_buf: wgpu::Buffer,
    table_buf: wgpu::Buffer,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    counter_staging: wgpu::Buffer,
    vertex_staging: wgpu::Buffer,
    index_staging: wgpu::Buffer,
    pub capacity: usize,
}

impl BatchMesher {
    pub fn new(device: &wgpu::Device, capacity: usize) -> Result<Self, String> {
        let spv = include_bytes!(env!("mesher_gpu.spv"));
        let wgsl = spirv_to_wgsl(spv)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("demo batch mesher"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl)),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("demo mesher bind group layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("demo mesher pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("demo batch mesher pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main_batch"),
            compilation_options: Default::default(),
            cache: None,
        });

        let section_size = std::mem::size_of::<SectionInput>() as u64;
        let section_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo sections"),
            size: section_size * capacity as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo model table"),
            size: std::mem::size_of::<ModelTable>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo vertices"),
            size: (capacity * MAX_VERTEX_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo indices"),
            size: (capacity * MAX_INDICES * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo counters"),
            size: (capacity * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("demo params"),
            contents: &[0u8; 32],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let counter_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo counters staging"),
            size: (capacity * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo vertices staging"),
            size: (capacity * MAX_VERTEX_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demo indices staging"),
            size: (capacity * MAX_INDICES * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("demo mesher bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            pipeline,
            bind_group,
            section_buf,
            table_buf,
            vertex_buf,
            index_buf,
            counter_buf,
            params_buf,
            counter_staging,
            vertex_staging,
            index_staging,
            capacity,
        })
    }

    /// Meshes up to `capacity` sections synchronously and returns read-back
    /// vertices/indices per section.
    pub fn mesh(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &[SectionInput],
        table: &ModelTable,
    ) -> Result<Vec<SectionGpuMesh>, String> {
        if inputs.is_empty() || inputs.len() > self.capacity {
            return Err(format!(
                "batch size {} outside 1..={}",
                inputs.len(),
                self.capacity
            ));
        }

        queue.write_buffer(&self.table_buf, 0, struct_bytes(table));
        queue.write_buffer(&self.section_buf, 0, unsafe {
            std::slice::from_raw_parts(inputs.as_ptr().cast::<u8>(), std::mem::size_of_val(inputs))
        });
        let params = [
            inputs.len() as u32,
            shared_mesh::MAX_VERTICES as u32,
            shared_mesh::MAX_INDICES as u32,
            MAX_VERTEX_WORDS as u32,
            MAX_INDICES as u32,
            0,
            0,
            0,
        ];
        queue.write_buffer(&self.params_buf, 0, unsafe {
            std::slice::from_raw_parts(params.as_ptr().cast::<u8>(), std::mem::size_of_val(&params))
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("demo mesh dispatch"),
        });
        encoder.clear_buffer(&self.counter_buf, 0, Some((inputs.len() * 16) as u64));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("demo mesh pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                ((inputs.len() * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
        }
        queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let mut readback = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("demo mesh readback"),
        });
        readback.copy_buffer_to_buffer(
            &self.counter_buf,
            0,
            &self.counter_staging,
            0,
            (inputs.len() * 16) as u64,
        );
        readback.copy_buffer_to_buffer(
            &self.vertex_buf,
            0,
            &self.vertex_staging,
            0,
            (inputs.len() * MAX_VERTEX_WORDS * 4) as u64,
        );
        readback.copy_buffer_to_buffer(
            &self.index_buf,
            0,
            &self.index_staging,
            0,
            (inputs.len() * MAX_INDICES * 4) as u64,
        );
        queue.submit(Some(readback.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let counters = read_buffer(device, &self.counter_staging, inputs.len() * 16);
        let vertex_bytes = read_buffer(
            device,
            &self.vertex_staging,
            inputs.len() * MAX_VERTEX_WORDS * 4,
        );
        let index_bytes = read_buffer(device, &self.index_staging, inputs.len() * MAX_INDICES * 4);
        let vertex_words: Vec<u32> = vertex_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let index_words: Vec<u32> = index_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let mut out = Vec::with_capacity(inputs.len());
        for (i, c) in counters.chunks_exact(16).enumerate() {
            let counter = [
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
                u32::from_le_bytes(c[12..16].try_into().unwrap()),
            ];
            let vcount = counter[COUNTER_VERTEX] as usize;
            let icount = counter[COUNTER_INDEX] as usize;
            let start = i * MAX_VERTEX_WORDS;
            let vertices = vertex_words[start..start + vcount * 4]
                .chunks_exact(4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .collect();
            let istart = i * MAX_INDICES;
            let indices = index_words[istart..istart + icount].to_vec();
            out.push(SectionGpuMesh {
                vertices,
                indices,
                overflow: counter[COUNTER_OVERFLOW] != 0
                    || counter[COUNTER_FACE] * 4 != counter[COUNTER_VERTEX],
            });
        }
        Ok(out)
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn struct_bytes<T>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer, len: usize) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("map callback dropped")
        .expect("map failed");
    let data = slice.get_mapped_range().expect("get_mapped_range failed");
    let out = data[..len.min(data.len())].to_vec();
    drop(data);
    buffer.unmap();
    out
}

fn spirv_to_wgsl(spv: &[u8]) -> Result<String, String> {
    let module = naga::front::spv::parse_u8_slice(spv, &Default::default())
        .map_err(|e| format!("naga SPIR-V parse failed: {e:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("naga validation failed: {e:?}"))?;
    naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::EXPLICIT_TYPES,
    )
    .map_err(|e| format!("naga WGSL output failed: {e:?}"))
}
