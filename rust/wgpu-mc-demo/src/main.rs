//! Offscreen smoke test for the wgpu-mc engine.
//!
//! This intentionally does not launch Minecraft. It creates a headless wgpu device,
//! initialises the engine, parses a shader pack, creates a scene, and clears an
//! offscreen target. The next steps will add synthetic block models, a section bake,
//! and a real terrain draw.

use std::collections::HashMap;
use std::sync::Arc;

use futures::executor::block_on;
use indexmap::IndexMap;
use parking_lot::Mutex;
use wgpu_mc::mc::block::{
    BlockMeshVertex, BlockModelFace, BlockstateKey, ChunkBlockState, ModelMesh,
};
use wgpu_mc::mc::chunk::{BlockStateProvider, LightLevel, RenderLayer, bake_section};
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::mc::{Block, BlockManager};
use wgpu_mc::render::graph::{RenderGraph, ResourceBacking};
use wgpu_mc::render::shaderpack::ShaderPackConfig;
use wgpu_mc::wgpu::{self, BufferBindingType};
use wgpu_mc::{Gpu, WmRenderer};

struct DemoResources;

impl ResourceProvider for DemoResources {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let path = id.0.replacen("wgpu_mc:", "res/wgpu_mc/", 1);
        if let Ok(bytes) = std::fs::read(&path) {
            return Some(bytes);
        }
        if let Some(rest) = id.0.strip_prefix("wgpu_mc:") {
            let fallback = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fabric/src/main/resources/assets/wgpu_mc")
                .join(rest);
            return std::fs::read(fallback).ok();
        }
        None
    }
}

struct DemoSection;

impl BlockStateProvider for DemoSection {
    fn get_state(&self, pos: glam::IVec3) -> ChunkBlockState {
        if (0..16).contains(&pos.x) && (0..16).contains(&pos.z) && pos.y == 0 {
            ChunkBlockState::State(BlockstateKey {
                block: 0,
                augment: 0,
            })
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

fn demo_cube() -> ModelMesh {
    let face = |normal: glam::Vec3, a: glam::Vec3, b: glam::Vec3, c: glam::Vec3, d: glam::Vec3| {
        BlockModelFace {
            vertices: [a, b, c, d].map(|position| BlockMeshVertex {
                position,
                tex_coords: [0, 0],
            }),
            normal,
            tint_index: -1,
            sprite_layer: 0,
        }
    };
    let p = |x: f32, y: f32, z: f32| glam::vec3(x, y, z);
    ModelMesh {
        south: vec![face(
            glam::vec3(0.0, 0.0, 1.0),
            p(0.0, 0.0, 1.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        )],
        north: vec![face(
            glam::vec3(0.0, 0.0, -1.0),
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
        )],
        east: vec![face(
            glam::vec3(1.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(1.0, 1.0, 0.0),
        )],
        west: vec![face(
            glam::vec3(-1.0, 0.0, 0.0),
            p(0.0, 0.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(0.0, 1.0, 1.0),
            p(0.0, 1.0, 0.0),
        )],
        up: vec![face(
            glam::vec3(0.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        )],
        down: vec![face(
            glam::vec3(0.0, -1.0, 0.0),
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

fn main() {
    env_logger::init();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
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
    let is_vulkan = info.backend == wgpu::Backend::Vulkan;
    println!("adapter: {} ({:?})", info.name, info.backend);

    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wgpu-mc smoke test"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("failed to create device");

    let gpu = Arc::new(Gpu {
        instance,
        adapter,
        surface: Mutex::new(None),
        device,
        queue,
    });

    let wm = WmRenderer::new(gpu, Arc::new(DemoResources));
    wm.init();

    let manifest_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("res/wgpu_mc/graph.yaml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|_| panic!("{} is missing", manifest_path.display()));
    let config: ShaderPackConfig =
        serde_yaml::from_str(&manifest).expect("failed to parse graph.yaml");

    println!(
        "manifest pipelines: {:?}",
        config.pipelines.pipelines.keys().collect::<Vec<_>>()
    );

    let mut variants = IndexMap::new();
    variants.insert(Vec::new(), vec![Arc::new(demo_cube())]);
    let mut blocks = IndexMap::new();
    blocks.insert("demo:block".to_string(), Block::Variants(variants));
    wm.mc
        .block_manager
        .store(Arc::new(Some(Arc::new(BlockManager { blocks }))));

    let mut scene = wgpu_mc::mc::Scene::new(
        &wm,
        wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
    );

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

    let graph = if is_vulkan {
        Some(RenderGraph::new(&wm, config, resources, None, None))
    } else {
        println!("skipping terrain graph on non-Vulkan backend");
        None
    };

    let target = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke target"),
        size: wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = scene
        .depth_texture
        .create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smoke encoder"),
        });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smoke terrain"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.05,
                        g: 0.08,
                        b: 0.12,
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
        if let Some(graph) = &graph {
            graph.render_terrain_into_pass(&mut pass, &scene);
        }
    }
    wm.gpu.queue.submit([encoder.finish()]);

    bake_section(glam::ivec3(0, 0, 0), &wm, &DemoSection);
    wm.submit_chunk_updates(&mut scene);

    println!(
        "smoke test initialised: sections={}",
        scene.section_storage.iter().count()
    );
    println!("this smoke test does not draw terrain yet");
}
