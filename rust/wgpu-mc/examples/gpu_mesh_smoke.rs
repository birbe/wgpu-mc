//! Headless smoke test for the experimental GPU section mesher.
//!
//! It builds a 2x2x2 block of solid 16^3 sections, meshes it on the GPU, renders
//! the resulting quads offscreen, and reads back both the indirect commands and a
//! few pixels. A 32^3 solid cube must produce exactly 6 * 32 * 32 = 6144 outer
//! quads; interior faces must be culled through the 3x3x3 neighbour grid.
//!
//! Run with:
//! `cargo run -p wgpu-mc --features gpu_mesh --example gpu_mesh_smoke`
//!
//! If the adapter has no compute, vertex-stage storage buffers, or indirect draw,
//! the example prints why and exits successfully instead of forcing a backend.

use std::time::Instant;

use futures::executor::block_on;
use glam::{Mat4, Vec3};
use wgpu_mc::gpu_mesh::{
    BlockEntry, GpuBlockTable, GpuMeshConfig, GpuMesher, GpuSectionStore, SECTION_BLOCKS,
    SectionSnapshot,
};

const SECTIONS_PER_AXIS: i32 = 2;
const BLOCKS_PER_AXIS: u32 = 16 * SECTIONS_PER_AXIS as u32;
const TARGET_SIZE: u32 = 512;

fn main() {
    env_logger::init();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });

    let adapter = match block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: Default::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    })) {
        Ok(adapter) => adapter,
        Err(error) => {
            println!("no wgpu adapter available ({error}); skipping GPU meshing smoke test");
            return;
        }
    };

    let info = adapter.get_info();
    let downlevel = adapter.get_downlevel_capabilities();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    println!(
        "downlevel: compute={} vertex_storage={}",
        downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS),
        downlevel
            .flags
            .contains(wgpu::DownlevelFlags::VERTEX_STORAGE)
    );

    if !downlevel
        .flags
        .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
    {
        println!("adapter has no compute shaders; skipping");
        return;
    }
    if !downlevel
        .flags
        .contains(wgpu::DownlevelFlags::VERTEX_STORAGE)
    {
        println!("adapter has no vertex-stage storage buffers; skipping");
        return;
    }

    let limits = adapter.limits();
    if limits.max_compute_workgroup_storage_size < 9 * 1024 {
        println!(
            "adapter workgroup storage is {} bytes, need at least 9216; skipping",
            limits.max_compute_workgroup_storage_size
        );
        return;
    }

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu_mesh smoke"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("failed to create device");
    println!("device created");

    // State 0 is air, state 1 is a white full cube, state 2 has a different tint.
    // All textures are carried as sprite layers, but this smoke shader does not
    // sample the texture array yet.
    let block_table = GpuBlockTable::new(
        &device,
        &[
            BlockEntry::air(),
            BlockEntry::full_cube_simple(0, 0, [255, 255, 255]),
            BlockEntry::full_cube(0, [2, 2, 3, 1, 2, 2], [150, 200, 120]),
        ],
    );

    println!("block table created");
    let mut store = match GpuSectionStore::new(&device, 16) {
        Ok(store) => store,
        Err(error) => {
            println!("device cannot provide the prototype section store ({error}); skipping");
            return;
        }
    };
    let blocks = vec![1u32; SECTION_BLOCKS];
    let light = vec![0xF0u8; SECTION_BLOCKS]; // sky 15, block 0

    let upload_start = Instant::now();
    for y in 0..SECTIONS_PER_AXIS {
        for z in 0..SECTIONS_PER_AXIS {
            for x in 0..SECTIONS_PER_AXIS {
                let origin = glam::ivec3(x, y, z);
                let snapshot = SectionSnapshot::new(origin, &blocks, &light, 0b001);
                store
                    .insert(&queue, &snapshot)
                    .unwrap_or_else(|error| panic!("insert {origin}: {error}"));
            }
        }
    }
    let upload_time = upload_start.elapsed();
    println!("sections uploaded in {:?}", upload_time);

    let mesher_start = Instant::now();
    let mesher = match GpuMesher::new(
        &device,
        store,
        block_table,
        GpuMeshConfig {
            quads_per_layer: 8 * 1024,
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            depth_format: None,
        },
    ) {
        Ok(mesher) => mesher,
        Err(error) => {
            println!("device cannot create the prototype mesher ({error}); skipping");
            return;
        }
    };
    let mesher_time = mesher_start.elapsed();
    println!("mesher created in {:?}", mesher_time);

    let view = Mat4::look_at_rh(
        Vec3::new(58.0, 48.0, 66.0),
        Vec3::new(
            BLOCKS_PER_AXIS as f32 / 2.0,
            BLOCKS_PER_AXIS as f32 / 2.0,
            BLOCKS_PER_AXIS as f32 / 2.0,
        ),
        Vec3::Y,
    );
    let projection = Mat4::perspective_rh(45f32.to_radians(), 1.0, 0.1, 300.0);
    mesher.update_camera(&queue, (projection * view).to_cols_array_2d());

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gpu_mesh smoke target"),
        size: wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_row = TARGET_SIZE * 4;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_mesh smoke readback"),
        size: (bytes_per_row * TARGET_SIZE) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gpu_mesh smoke encoder"),
    });
    let mesh_start = Instant::now();
    let skip_mesh = std::env::var_os("SMOKE_SKIP_MESH").is_some();
    let skip_draw = std::env::var_os("SMOKE_SKIP_DRAW").is_some();
    if !skip_mesh {
        eprintln!("recording mesh");
        mesher.record_mesh(&mut encoder, &queue);
        eprintln!("mesh recorded");
    } else {
        eprintln!("skipping mesh dispatch");
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gpu_mesh smoke render"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.03,
                        b: 0.05,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if !skip_draw {
            mesher.record_draws(&mut pass);
        } else {
            eprintln!("skipping draw");
        }
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(TARGET_SIZE),
            },
        },
        wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    eprintln!("submitted");
    let submit_time = mesh_start.elapsed();

    eprintln!("reading commands");
    let commands = mesher
        .read_commands(&device, &queue)
        .expect("failed to read indirect commands");
    println!(
        "commands: solid={:?} cutout={:?} transparent={:?}",
        commands[0], commands[1], commands[2]
    );

    eprintln!("commands read");
    let expected_quads = 6 * BLOCKS_PER_AXIS * BLOCKS_PER_AXIS;
    assert_eq!(
        commands[0].vertex_count,
        expected_quads * 6,
        "expected {expected_quads} outer quads for a solid {BLOCKS_PER_AXIS}^3 cube"
    );
    assert_eq!(commands[1].vertex_count, 0);
    assert_eq!(commands[2].vertex_count, 0);

    eprintln!("mapping readback");
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
    receiver.recv().expect("map callback vanished").unwrap();

    let pixels = slice
        .get_mapped_range()
        .expect("render target readback buffer was not mapped");
    let mut lit_pixels = 0usize;
    for pixel in pixels.as_chunks::<4>().0 {
        if pixel[0] > 40 || pixel[1] > 40 || pixel[2] > 40 {
            lit_pixels += 1;
        }
    }
    drop(pixels);
    readback.unmap();

    println!("lit pixels: {lit_pixels} / {}", TARGET_SIZE * TARGET_SIZE);
    println!(
        "timing (CPU wall): upload={:?}, pipeline creation={:?}, record+submit={:?}",
        upload_time, mesher_time, submit_time
    );
    println!(
        "quad arena: {} bytes ({})",
        mesher.quads_buffer().size(),
        mesher.config().quads_per_layer
    );
    assert!(lit_pixels > 1000, "the offscreen target is almost empty");
    println!("gpu_mesh_smoke: ok");
}
