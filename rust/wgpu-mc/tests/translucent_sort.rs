//! End-to-end check of the GPU translucent sort.
//!
//! Builds a small synthetic scene whose faces live in several sections, runs
//! the real compaction + radix sort pipeline on the GPU, reads back the sorted
//! index buffer, and verifies that the emitted faces are ordered by true 3D
//! camera distance (farthest first) and that every face still maps to its own
//! four vertices.

use std::sync::Arc;

use wgpu::util::DeviceExt;
use wgpu_mc::Gpu;
use wgpu_mc::mesher::TranslucentCopy;
use wgpu_mc::render::pipeline::create_bind_group_layouts;
use wgpu_mc::render::translucency::TranslucentPipeline;

const FACE_WORDS: u32 = 16;
const FACE_INDICES: u32 = 6;
const FACES_PER_SECTION: u32 = 3;

fn read_buffer(gpu: &Gpu, buffer: &wgpu::Buffer, words: u32) -> Vec<u32> {
    let size = (words * 4) as u64;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    receiver.recv().expect("map callback").expect("map");
    let data = slice.get_mapped_range().expect("mapped range");
    let words = data
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    drop(data);
    staging.unmap();
    words
}

fn face_centre(indices: &[u32], vertices: &[u32], positions: &[u32]) -> ([f64; 3], u32) {
    // The first four quad indices are its four distinct corners.
    let mut centre = [0.0f64; 3];
    let first = indices[0];
    for index in &indices[..4] {
        let vertex = *index as usize;
        let word = vertices[vertex * 4];
        centre[0] += (word & 0xff) as f64 / 16.0 + positions[vertex * 3] as i32 as f64 * 16.0;
        centre[1] +=
            ((word >> 8) & 0xff) as f64 / 16.0 + positions[vertex * 3 + 1] as i32 as f64 * 16.0;
        centre[2] +=
            ((word >> 16) & 0xff) as f64 / 16.0 + positions[vertex * 3 + 2] as i32 as f64 * 16.0;
    }
    centre[0] *= 0.25;
    centre[1] *= 0.25;
    centre[2] *= 0.25;
    (centre, first)
}

#[test]
fn translucent_faces_are_sorted_by_distance() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: Default::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("no adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("translucent sort test"),
        required_features: adapter.features() & wgpu::Features::IMMEDIATES,
        required_limits: adapter.limits(),
        default_queue: Default::default(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("no device");
    let gpu = Arc::new(Gpu {
        instance,
        adapter,
        surface: parking_lot::Mutex::new(None),
        device,
        queue,
    });

    // Three sections with three faces each. Section origins are relative to
    // the camera section, exactly like the renderer's translucent records.
    let sections: [(i32, i32, i32); 3] = [(0, 0, 0), (2, 0, 0), (-1, 0, 2)];
    let camera = [8.0f32, 8.0, 8.0];
    let total_faces = sections.len() as u32 * FACES_PER_SECTION;
    let total_vertex_words = total_faces * FACE_WORDS;
    let total_indices = total_faces * FACE_INDICES;

    let mut source = vec![0u32; (total_vertex_words + total_indices) as usize];
    let mut records = Vec::new();
    let mut expected = Vec::<(u32, f64)>::new();

    for (section_index, section) in sections.iter().enumerate() {
        let src_vertex_word_start = section_index as u32 * FACES_PER_SECTION * FACE_WORDS;
        let src_index_start =
            total_vertex_words + section_index as u32 * FACES_PER_SECTION * FACE_INDICES;
        records.push(TranslucentCopy {
            src_vertex_word_start,
            src_vertex_words: FACES_PER_SECTION * FACE_WORDS,
            src_index_start,
            src_index_count: FACES_PER_SECTION * FACE_INDICES,
            dst_vertex_word_start: src_vertex_word_start,
            dst_index_start: src_index_start - total_vertex_words,
            section_x: section.0,
            section_y: section.1,
            section_z: section.2,
            _pad: 0,
        });

        for face in 0..FACES_PER_SECTION {
            let face_vertex_base = src_vertex_word_start + face * FACE_WORDS;
            // Distinct, increasing in-section centres.
            let cx = 16 + face * 64;
            let cy = 16 + face * 32;
            let cz = 16 + (2 - face) * 64;
            let corners = [
                (cx - 4, cy, cz - 4),
                (cx + 4, cy, cz - 4),
                (cx + 4, cy, cz + 4),
                (cx - 4, cy, cz + 4),
            ];
            for (corner, (x, y, z)) in corners.iter().enumerate() {
                let word =
                    (*x as u32 & 0xff) | ((*y as u32 & 0xff) << 8) | ((*z as u32 & 0xff) << 16);
                source[(face_vertex_base + corner as u32 * 4) as usize] = word;
            }
            let index_base = (src_index_start + face * FACE_INDICES) as usize;
            let quad = [1u32, 3, 0, 2, 3, 1];
            for (offset, corner) in quad.iter().enumerate() {
                source[index_base + offset] = face * 4 + corner;
            }

            let world = [
                section.0 as f64 * 16.0 + cx as f64 / 16.0,
                section.1 as f64 * 16.0 + cy as f64 / 16.0,
                section.2 as f64 * 16.0 + cz as f64 / 16.0,
            ];
            let distance = (world[0] - camera[0] as f64).powi(2)
                + (world[1] - camera[1] as f64).powi(2)
                + (world[2] - camera[2] as f64).powi(2);
            expected.push((section_index as u32 * FACES_PER_SECTION + face, distance));
        }
    }
    expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let source_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test source"),
            contents: bytemuck::cast_slice(&source),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let layouts = create_bind_group_layouts(&gpu.device);
    let section_layout = layouts.get("ssbo_translucent").unwrap();

    let pipeline = TranslucentPipeline::new(&gpu);
    let frame = pipeline
        .build(
            &gpu,
            &source_buffer,
            section_layout,
            &records,
            total_vertex_words,
            total_indices,
            camera,
            true,
        )
        .expect("frame");

    assert_eq!(frame.face_count, total_faces);
    let indices = read_buffer(&gpu, &frame.indices, total_indices);
    let vertices = read_buffer(&gpu, &frame.vertices, total_vertex_words);
    let positions = read_buffer(&gpu, &frame.section_positions, total_faces * 4 * 3);

    let mut actual = Vec::new();
    let mut previous = f64::INFINITY;
    for face in 0..total_faces as usize {
        let face_indices = &indices[face * 6..face * 6 + 6];
        // Every index of the face must point at the face's own four vertices.
        let group = face_indices[0] / 4;
        for index in face_indices {
            assert_eq!(index / 4, group, "face {face} mixes vertex groups");
        }
        let section = group / FACES_PER_SECTION;
        let face_in_section = group % FACES_PER_SECTION;

        let (centre, _) = face_centre(face_indices, &vertices, &positions);
        let distance = (centre[0] - camera[0] as f64).powi(2)
            + (centre[1] - camera[1] as f64).powi(2)
            + (centre[2] - camera[2] as f64).powi(2);
        assert!(
            distance <= previous + 1e-3,
            "face {face} at distance {distance} is nearer than the previous face at {previous}"
        );
        previous = distance;
        actual.push((section * FACES_PER_SECTION + face_in_section, distance));
    }

    let expected_ids = expected.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    let actual_ids = actual.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    assert_eq!(
        actual_ids, expected_ids,
        "sorted face order differs from CPU reference"
    );
}
