//! CPU reference vs. the rust-gpu SPIR-V kernel.
//!
//! On macOS the SPIR-V module is translated to WGSL with naga and executed on
//! Metal. On Vulkan the module is passed to wgpu directly through
//! `ShaderSource::SpirV` (the `spirv` feature is enabled).

use std::borrow::Cow;
use std::error::Error;

use shared_mesh::{
    INDICES_PER_FACE, MAX_INDICES, MAX_VERTICES, MeshSink, ModelTable, SectionInput, VERTEX_WORDS,
    VERTICES_PER_FACE, Vertex, dense_stone_section, mesh_section, sample_section, sample_table,
};

struct CpuSink {
    vertices: Vec<[u32; VERTEX_WORDS]>,
    indices: Vec<u32>,
}

impl CpuSink {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }
}

impl MeshSink for CpuSink {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        let vertex_base = self.vertices.len() as u32;
        let index_base = self.indices.len() as u32;
        if vertex_base as usize + VERTICES_PER_FACE as usize > MAX_VERTICES
            || index_base as usize + INDICES_PER_FACE as usize > MAX_INDICES
        {
            return None;
        }
        self.vertices
            .resize(vertex_base as usize + VERTICES_PER_FACE as usize, [0; 4]);
        self.indices
            .resize(index_base as usize + INDICES_PER_FACE as usize, 0);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS]) {
        self.vertices[index as usize] = words;
    }

    fn write_index(&mut self, index: u32, value: u32) {
        self.indices[index as usize] = value;
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    assert_eq!(core::mem::size_of::<Vertex>(), Vertex::LEN);
    assert_eq!(core::mem::size_of::<SectionInput>() % 4, 0);
    assert_eq!(ModelTable::gpu_bytes_len() % 4, 0);

    let args: Vec<String> = std::env::args().collect();
    let dense = args.iter().any(|a| a == "--dense");
    let iters = args
        .iter()
        .position(|a| a == "--iters")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1)
        .max(1);

    // The sample has 46 faces after interior culling; the dense stone section
    // has a 6*16*16 = 1536-face shell.
    let (section, expected_faces) = if dense {
        (dense_stone_section(), 1536usize)
    } else {
        (sample_section(), 46usize)
    };
    let table = sample_table();

    // --- CPU reference -----------------------------------------------------
    let mut cpu = CpuSink::new();
    let cpu_start = std::time::Instant::now();
    mesh_section(&section, &table, &mut cpu);
    let cpu_elapsed = cpu_start.elapsed();

    println!(
        "CPU: {} faces, {} vertices, {} indices in {:?}",
        cpu.vertices.len() / 4,
        cpu.vertices.len(),
        cpu.indices.len(),
        cpu_elapsed
    );

    // --- GPU ---------------------------------------------------------------
    let gpu = pollster::block_on(run_gpu(&section, &table, iters))?;

    println!(
        "GPU: {} faces, {} vertices, {} indices (overflow={})",
        gpu.faces, gpu.vertex_count, gpu.index_count, gpu.overflow
    );
    println!(
        "GPU timing: submit+wait {:?} total for {} iteration(s), {:?}/section (includes readback)",
        gpu.total_elapsed,
        iters,
        gpu.total_elapsed / iters
    );

    let mut ok = true;
    ok &= check("face count", gpu.faces as usize == cpu.vertices.len() / 4);
    ok &= check(
        "expected face count",
        cpu.vertices.len() / 4 == expected_faces,
    );
    ok &= check("vertex count", gpu.vertex_count == cpu.vertices.len());
    ok &= check("index count", gpu.index_count == cpu.indices.len());
    ok &= check("no overflow", gpu.overflow == 0);

    let cpu_vertices = cpu.vertices;
    let gpu_vertices = words_to_vertices(&gpu.vertex_words, gpu.vertex_count);
    let cpu_indices = cpu.indices;
    let gpu_indices = gpu.index_words;

    ok &= check(
        "vertex multiset (position/uv/normal/light/ao/tint)",
        sorted_vertices(&cpu_vertices) == sorted_vertices(&gpu_vertices),
    );

    let cpu_faces = face_quads(&cpu_vertices);
    let gpu_faces = face_quads(&gpu_vertices);
    ok &= check(
        "per-face vertex-quad multiset",
        sorted_quads(cpu_faces.clone()) == sorted_quads(gpu_faces.clone()),
    );

    ok &= check("CPU index topology", check_topology(&cpu_indices));
    ok &= check("GPU index topology", check_topology(&gpu_indices));

    // Decode a few vertices through the engine-equivalent struct to prove the
    // 16-byte packing matches `render/pipeline.rs::Vertex`.
    let sample = Vertex::from_words(gpu_vertices[0]);
    let roundtrip = Vertex::from_words(sample.to_words());
    println!(
        "first GPU vertex: pos={:?} normal_flags=0x{:02x} uv={:?} layer={} light=0x{:02x} ao={} color={:?}",
        sample.position,
        sample.normal_flags,
        sample.uv,
        sample.sprite_layer,
        sample.light,
        sample.ao,
        sample.color
    );
    ok &= check("Vertex word round-trip", sample == roundtrip);

    if ok {
        println!("\nRESULT: PASS - CPU and GPU meshes match.");
        Ok(())
    } else {
        Err("CPU/GPU mesh mismatch (see checks above)".into())
    }
}

fn check(name: &str, passed: bool) -> bool {
    println!("  [{}] {}", if passed { "ok" } else { "FAIL" }, name);
    passed
}

// ---------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------

struct GpuOutput {
    vertex_words: Vec<u32>,
    index_words: Vec<u32>,
    faces: u32,
    vertex_count: usize,
    index_count: usize,
    overflow: u32,
    total_elapsed: std::time::Duration,
}

async fn run_gpu(
    section: &SectionInput,
    table: &ModelTable,
    iters: u32,
) -> Result<GpuOutput, Box<dyn Error>> {
    use wgpu::util::DeviceExt;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .map_err(|e| format!("no wgpu adapter: {e}"))?;
    let info = adapter.get_info();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu-meshing harness"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        })
        .await?;

    let spv = include_bytes!(env!("mesher_gpu.spv"));
    println!("SPIR-V binary: {} bytes", spv.len());

    // On Metal there is no SPIR-V frontend; translate through naga. On Vulkan
    // feed the words directly to wgpu.
    let shader = if info.backend == wgpu::Backend::Vulkan {
        let words: Vec<u32> = spv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        wgpu::ShaderSource::SpirV(Cow::Owned(words))
    } else {
        let wgsl = spirv_to_wgsl(spv)?;
        let _ = std::fs::create_dir_all("target");
        let _ = std::fs::write("target/mesher_gpu.wgsl", &wgsl);
        println!("translated SPIR-V -> WGSL ({} bytes)", wgsl.len());
        wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl))
    };

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("section mesher"),
        source: shader,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mesher bind group layout"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            storage_entry(3, false),
            storage_entry(4, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mesher pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("section mesher pipeline"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let section_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("section input"),
        contents: struct_bytes(section),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let table_bytes = table.gpu_bytes();
    let table_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("model table"),
        contents: &table_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vertices"),
        size: (MAX_VERTICES * Vertex::LEN) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("indices"),
        size: (MAX_INDICES * core::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let counter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("counters"),
        contents: &[0u8; 16],
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
    });

    // STORAGE and MAP_READ cannot be combined, so read back through staging
    // buffers exactly like the real engine would.
    let vertex_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vertices staging"),
        size: (MAX_VERTICES * Vertex::LEN) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let index_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("indices staging"),
        size: (MAX_INDICES * core::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let counter_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("counters staging"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mesher bind group"),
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
        ],
    });

    let start = std::time::Instant::now();
    let mut i = 0;
    while i < iters {
        if i > 0 {
            // Reset the append counters so each iteration starts at 0.
            queue.write_buffer(&counter_buf, 0, &[0u8; 16]);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mesh encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mesh pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((shared_mesh::BLOCK_COUNT as u32).div_ceil(64), 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        i += 1;
    }

    // Copy the GPU-written buffers into mappable staging buffers.
    let mut readback = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mesh readback"),
    });
    readback.copy_buffer_to_buffer(&counter_buf, 0, &counter_staging, 0, 16);
    readback.copy_buffer_to_buffer(
        &vertex_buf,
        0,
        &vertex_staging,
        0,
        (MAX_VERTICES * Vertex::LEN) as u64,
    );
    readback.copy_buffer_to_buffer(
        &index_buf,
        0,
        &index_staging,
        0,
        (MAX_INDICES * core::mem::size_of::<u32>()) as u64,
    );
    queue.submit(Some(readback.finish()));

    let counters = read_buffer(&device, &counter_staging, 16);
    let counters: Vec<u32> = counters
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let vertex_count = counters[0] as usize;
    let index_count = counters[1] as usize;
    let faces = counters[2];
    let overflow = counters[3];

    let vertex_bytes = read_buffer(
        &device,
        &vertex_staging,
        (vertex_count * Vertex::LEN).min(MAX_VERTICES * Vertex::LEN),
    );
    let index_bytes = read_buffer(
        &device,
        &index_staging,
        (index_count * 4).min(MAX_INDICES * 4),
    );

    let vertex_words = vertex_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let index_words = index_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    Ok(GpuOutput {
        vertex_words,
        index_words,
        faces,
        vertex_count,
        index_count,
        overflow,
        total_elapsed: start.elapsed(),
    })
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
    // Same trick as bytemuck::bytes_of without taking a dependency in
    // shared-mesh. All GPU structs are repr(C) and contain only u32/i32.
    unsafe {
        core::slice::from_raw_parts((value as *const T).cast::<u8>(), core::mem::size_of::<T>())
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

fn spirv_to_wgsl(spv: &[u8]) -> Result<String, Box<dyn Error>> {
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
    .map_err(|e| format!("naga WGSL output failed: {e:?}").into())
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

fn words_to_vertices(words: &[u32], vertex_count: usize) -> Vec<[u32; VERTEX_WORDS]> {
    words
        .chunks_exact(VERTEX_WORDS)
        .take(vertex_count)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect()
}

fn sorted_vertices(vertices: &[[u32; 4]]) -> Vec<[u32; 4]> {
    let mut v = vertices.to_vec();
    v.sort_unstable();
    v
}

fn face_quads(vertices: &[[u32; 4]]) -> Vec<[[u32; 4]; 4]> {
    vertices
        .chunks_exact(4)
        .map(|q| {
            let mut quad = [q[0], q[1], q[2], q[3]];
            quad.sort_unstable();
            quad
        })
        .collect()
}

fn sorted_quads(mut quads: Vec<[[u32; 4]; 4]>) -> Vec<[[u32; 4]; 4]> {
    quads.sort_unstable();
    quads
}

/// Each face reserves exactly 6 contiguous indices, with the engine's
/// `[1, 3, 0, 2, 3, 1]` pattern relative to its vertex base.
fn check_topology(indices: &[u32]) -> bool {
    const PATTERN: [u32; 6] = [1, 3, 0, 2, 3, 1];
    for chunk in indices.chunks_exact(6) {
        let base = *chunk.iter().min().unwrap();
        for (i, &value) in chunk.iter().enumerate() {
            if value.wrapping_sub(base) != PATTERN[i] {
                return false;
            }
        }
    }
    true
}
