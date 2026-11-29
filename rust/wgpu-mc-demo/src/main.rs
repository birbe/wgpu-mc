//! Offscreen smoke test for the wgpu-mc engine.
//!
//! This intentionally does not launch Minecraft. It creates a headless wgpu device,
//! initialises the engine, parses a shader pack, creates a scene, and clears an
//! offscreen target. The next steps will add synthetic block models, a section bake,
//! and a real terrain draw.

use std::sync::Arc;

use futures::executor::block_on;
use parking_lot::Mutex;
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::render::shaderpack::ShaderPackConfig;
use wgpu_mc::wgpu;
use wgpu_mc::{Gpu, WmRenderer};

struct DemoResources;

impl ResourceProvider for DemoResources {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let path = id.0.replacen("wgpu_mc:", "res/wgpu_mc/", 1);
        std::fs::read(path).ok()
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

    let manifest = std::fs::read_to_string("res/wgpu_mc/graph.yaml")
        .expect("res/wgpu_mc/graph.yaml is missing");
    let config: ShaderPackConfig =
        serde_yaml::from_str(&manifest).expect("failed to parse graph.yaml");

    println!(
        "manifest pipelines: {:?}",
        config
            .pipelines
            .pipelines
            .keys()
            .collect::<Vec<_>>()
    );

    let scene = wgpu_mc::mc::Scene::new(
        &wm,
        wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
    );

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

    let mut encoder = wm
        .gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smoke encoder"),
        });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smoke clear"),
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
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    wm.gpu.queue.submit([encoder.finish()]);

    println!(
        "smoke test initialised: sections={}",
        scene.section_storage.read().iter().count()
    );
    println!("this smoke test does not draw terrain yet");
}
