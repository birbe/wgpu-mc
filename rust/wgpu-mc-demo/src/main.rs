//! Minimal standalone terrain viewer.
//!
//! This is intentionally a viewer, not a Minecraft client. It builds a synthetic
//! 16x16 heightmap, bakes it with the real CPU section mesher, uploads it through
//! the engine's texture arrays and chunk buffer, and renders one offscreen frame.
//! The resulting image is written to `terrain_viewer.png`.
//!
//! Run with:
//! `cargo run -p wgpu-mc-demo`

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::cast_slice;
use futures::executor::block_on;
use glam::{Mat4, Vec3, ivec2, ivec3};
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use indexmap::IndexMap;
use wgpu_mc::mc::block::{
    BlockMeshVertex, BlockModelFace, BlockstateKey, ChunkBlockState, ModelMesh,
};
use wgpu_mc::mc::chunk::{BlockStateProvider, LightLevel, RenderLayer, bake_section};
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::mc::{Block, BlockManager, Scene};
use wgpu_mc::render::graph::{RenderGraph, ResourceBacking};
use wgpu_mc::render::pipeline::BLOCK_TEXTURES;
use wgpu_mc::render::shaderpack::ShaderPackConfig;
use wgpu_mc::wgpu::{self, BufferBindingType};
use wgpu_mc::{Gpu, WmRenderer};

const TARGET_SIZE: u32 = 512;

struct DemoResources;

impl ResourceProvider for DemoResources {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("res")
            .join("wgpu_mc");
        let relative = id.0.strip_prefix("wgpu_mc:").unwrap_or(&id.0);
        std::fs::read(base.join(relative)).ok()
    }
}

struct Terrain;

impl BlockStateProvider for Terrain {
    fn get_state(&self, pos: glam::IVec3) -> ChunkBlockState {
        if !(0..16).contains(&pos.x) || !(0..16).contains(&pos.z) || !(0..16).contains(&pos.y) {
            return ChunkBlockState::Air;
        }

        let height = height_at(pos.x, pos.z);
        if pos.y < height {
            let block = if pos.y == height - 1 { 0 } else { 1 };
            ChunkBlockState::State(BlockstateKey { block, augment: 0 })
        } else {
            ChunkBlockState::Air
        }
    }

    fn get_light_level(&self, _pos: glam::IVec3) -> LightLevel {
        LightLevel::from_sky_and_block(15, 0)
    }

    fn is_section_empty(&self, _rel_pos: glam::IVec3) -> bool {
        false
    }

    fn get_block_color(&self, _pos: glam::IVec3, _tint_index: i32) -> u32 {
        0xffffffff
    }
}

fn height_at(x: i32, z: i32) -> i32 {
    let h = 7.0
        + (x as f32 * 0.35).sin() * 2.5
        + (z as f32 * 0.28).cos() * 2.0
        + (x as f32 + z as f32).sin() * 0.8;
    h.clamp(1.0, 15.0) as i32
}

fn demo_cube(sprite_layer: u32) -> ModelMesh {
    let face = |normal: Vec3, a: Vec3, b: Vec3, c: Vec3, d: Vec3| BlockModelFace {
        vertices: [a, b, c, d].map(|position| BlockMeshVertex {
            position,
            tex_coords: [0, 0],
        }),
        normal,
        tint_index: -1,
        sprite_layer,
    };
    let p = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);

    ModelMesh {
        south: vec![face(
            Vec3::Z,
            p(0.0, 0.0, 1.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        )],
        north: vec![face(
            -Vec3::Z,
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
        )],
        east: vec![face(
            Vec3::X,
            p(1.0, 0.0, 0.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(1.0, 1.0, 0.0),
        )],
        west: vec![face(
            -Vec3::X,
            p(0.0, 0.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(0.0, 1.0, 1.0),
            p(0.0, 1.0, 0.0),
        )],
        up: vec![face(
            Vec3::Y,
            p(0.0, 1.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        )],
        down: vec![face(
            -Vec3::Y,
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 0.0, 1.0),
            p(0.0, 0.0, 1.0),
        )],
        any: vec![],
        cull: 0,
        layer: RenderLayer::Solid,
    }
}

fn checker_bytes(a: Rgba<u8>, b: Rgba<u8>) -> Vec<u8> {
    let mut image = RgbaImage::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            image.put_pixel(x, y, if (x / 4 + y / 4) % 2 == 0 { a } else { b });
        }
    }
    let mut output = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(image)
        .write_to(&mut output, ImageFormat::Png)
        .expect("failed to encode demo texture");
    output.into_inner()
}

fn write_matrix(graph: &RenderGraph, wm: &WmRenderer, name: &str, matrix: Mat4) {
    if let Some(ResourceBacking::Buffer(buffer, _)) = graph.resources.get(name) {
        let columns = matrix.to_cols_array_2d();
        wm.gpu.queue.write_buffer(buffer, 0, cast_slice(&columns));
    }
}

fn main() {
    env_logger::init();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });

    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: Default::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("no wgpu adapter");

    let info = adapter.get_info();
    println!("adapter: {} ({:?})", info.name, info.backend);

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wgpu-mc terrain viewer"),
        required_features: adapter.features() & wgpu::Features::IMMEDIATES,
        required_limits: adapter.limits(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("failed to create device");

    let gpu = Arc::new(Gpu {
        instance,
        adapter,
        surface: parking_lot::Mutex::new(None),
        device,
        queue,
    });
    let wm = WmRenderer::new(gpu, Arc::new(DemoResources));
    wm.init();

    // Upload two tiny generated sprites into the engine's block texture array.
    let block_textures = wm
        .mc
        .texture_manager
        .textures
        .get()
        .expect("texture manager not initialised")
        .get(BLOCK_TEXTURES)
        .expect("block texture array missing");
    let grass = ResourcePath::from("demo:grass");
    let stone = ResourcePath::from("demo:stone");
    let grass_bytes = checker_bytes(Rgba([80, 160, 70, 255]), Rgba([55, 120, 55, 255]));
    let stone_bytes = checker_bytes(Rgba([145, 145, 145, 255]), Rgba([105, 105, 105, 255]));
    block_textures.allocate([(&grass, &grass_bytes), (&stone, &stone_bytes)]);
    block_textures.upload(&wm);

    // Build a tiny two-material block manager.
    let mut blocks = IndexMap::new();
    for (name, layer) in [("demo:grass", 0u32), ("demo:stone", 1u32)] {
        let mut variants = IndexMap::new();
        variants.insert(Vec::new(), vec![Arc::new(demo_cube(layer))]);
        blocks.insert(name.to_string(), Block::Variants(variants));
    }
    wm.mc
        .block_manager
        .store(Arc::new(Some(Arc::new(BlockManager { blocks }))));

    let mut scene = Scene::new(
        &wm,
        wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
    );
    scene.camera_section_pos = ivec2(0, 0);

    let bake_start = Instant::now();
    bake_section(ivec3(0, 0, 0), &wm, &Terrain);
    wm.submit_chunk_updates(&mut scene);
    println!(
        "baked {} section(s) in {:?}",
        scene.section_storage.iter().count(),
        bake_start.elapsed()
    );

    let manifest_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("res/wgpu_mc/graph_viewer.yaml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|_| panic!("{} is missing", manifest_path.display()));
    let config: ShaderPackConfig =
        serde_yaml::from_str(&manifest).expect("failed to parse graph_viewer.yaml");

    let mut resources = HashMap::new();
    for name in ["@mat4_model", "@mat4_view", "@mat4_perspective"] {
        let buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        resources.insert(
            name.to_string(),
            ResourceBacking::Buffer(Arc::new(buffer), BufferBindingType::Uniform),
        );
    }

    let graph = RenderGraph::new(&wm, config, resources, None, None);

    let view = Mat4::look_at_rh(
        Vec3::new(30.0, 24.0, 34.0),
        Vec3::new(8.0, 6.0, 8.0),
        Vec3::Y,
    );
    let projection = Mat4::perspective_rh(45f32.to_radians(), 1.0, 0.1, 300.0);
    write_matrix(&graph, &wm, "@mat4_model", Mat4::IDENTITY);
    write_matrix(&graph, &wm, "@mat4_view", view);
    write_matrix(&graph, &wm, "@mat4_perspective", projection);

    let target = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain viewer target"),
        size: wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = scene
        .depth_texture
        .create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_row = TARGET_SIZE * 4;
    let readback = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain viewer readback"),
        size: (bytes_per_row * TARGET_SIZE) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain viewer encoder"),
        });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain viewer"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.55,
                        g: 0.72,
                        b: 0.92,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        graph.render_terrain_into_pass_named(&mut pass, &scene, "terrain_viewer");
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

    wm.gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    wm.gpu
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
    receiver.recv().expect("map callback vanished").unwrap();

    let mapped = slice
        .get_mapped_range()
        .expect("readback buffer was not mapped");
    let pixels = mapped.to_vec();
    drop(mapped);
    drop(slice);
    readback.unmap();

    // The readback is BGRA; the clear color is RGB(140,184,235).
    let lit = pixels
        .chunks_exact(4)
        .filter(|p| !(p[0] == 235 && p[1] == 184 && p[2] == 140))
        .count();

    let rgba: Vec<u8> = pixels
        .chunks_exact(4)
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    image::save_buffer(
        "terrain_viewer.png",
        &rgba,
        TARGET_SIZE,
        TARGET_SIZE,
        image::ColorType::Rgba8,
    )
    .expect("failed to save terrain_viewer.png");

    println!("wrote terrain_viewer.png ({lit} lit pixels)");
    assert!(lit > 1000, "terrain viewer rendered an almost empty image");
}
