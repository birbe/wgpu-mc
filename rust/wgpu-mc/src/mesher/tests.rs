use super::gpu::{block_shader_source, buffer};
use super::models::halo_index;
use super::*;
use crate::mc::block::ModelMesh;
use crate::mc::block::{BlockMeshVertex, BlockModelFace, BlockstateKey, ChunkBlockState};
use crate::mc::chunk::{LightLevel, RenderLayer};
use crate::mc::{Block, BlockManager};
use glam::ivec3;
use shared_mesh::BLOCK_COUNT;
use shared_mesh::{DirectModels, MeshSink, Neighborhood};
use std::sync::mpsc;

fn manager() -> Arc<BlockManager> {
    let sample = shared_mesh::sample_table();
    let mut blocks = Vec::new();
    for layer in [
        RenderLayer::Solid,
        RenderLayer::Cutout,
        RenderLayer::Transparent,
    ] {
        let mut groups: [Vec<BlockModelFace>; 6] = Default::default();
        for (dir, group) in groups.iter_mut().enumerate() {
            let face = sample.faces[dir];
            let positions = face.positions();
            let uv = face.uvs();
            group.push(BlockModelFace {
                vertices: std::array::from_fn(|i| BlockMeshVertex {
                    position: glam::Vec3::from_array(positions[i].map(|p| p as f32 / 16.0)),
                    tex_coords: uv[i].map(|v| v as u16),
                }),
                normal: glam::Vec3::from_array(shared_mesh::DIR_VECTORS[dir].map(|v| v as f32)),
                tint_index: if dir == 3 { 1 } else { 0 },
                sprite_layer: layer as u32,
            });
        }
        let [west, east, down, up, north, south] = groups;
        let mesh = Arc::new(ModelMesh {
            layer,
            west,
            east,
            down,
            up,
            north,
            south,
            any: Vec::new(),
            cull: 63,
        });
        blocks.push(Block::Variants(vec![(Vec::new(), vec![mesh])]));
    }
    Arc::new(BlockManager {
        blocks,
        names: vec!["solid".into(), "cutout".into(), "transparent".into()],
        mesh_models: Default::default(),
    })
}

struct Provider {
    empty: bool,
}
impl BlockStateProvider for Provider {
    fn get_state(&self, pos: IVec3) -> ChunkBlockState {
        if self.empty {
            return ChunkBlockState::Air;
        }
        let block = match pos.to_array() {
            [0, 0, 0] | [-1, 0, 0] => 0,
            [4, 5, 6] => 1,
            [15, 15, 15] | [16, 15, 15] => 2,
            _ => return ChunkBlockState::Air,
        };
        ChunkBlockState::State(BlockstateKey { block, augment: 0 })
    }
    fn get_light_level(&self, pos: IVec3) -> LightLevel {
        LightLevel::from_sky_and_block(
            (pos.x + pos.y).rem_euclid(16) as u8,
            pos.z.rem_euclid(16) as u8,
        )
    }
    fn is_section_empty(&self, _: IVec3) -> bool {
        self.empty
    }
    fn get_block_color(&self, pos: IVec3, tint: i32) -> u32 {
        0xff00_0000 | ((pos.x as u32 & 255) << 16) | ((tint as u32 + 1) << 8) | (pos.z as u32 & 255)
    }
}

#[derive(Default)]
struct CpuSink {
    vertices: Vec<[u32; 4]>,
    indices: Vec<u32>,
}
impl MeshSink for CpuSink {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        let bases = (self.vertices.len() as u32, self.indices.len() as u32);
        self.vertices.resize(self.vertices.len() + 4, [0; 4]);
        self.indices.resize(self.indices.len() + 6, 0);
        Some(bases)
    }
    fn write_vertex(&mut self, index: u32, words: [u32; 4]) {
        self.vertices[index as usize] = words;
    }
    fn write_index(&mut self, index: u32, value: u32) {
        self.indices[index as usize] = value;
    }
}

fn reference(input: &ChunkMeshInput, layer: u32) -> CpuSink {
    let sections = input.sections();
    let neighborhood = Neighborhood {
        center: &sections[13],
        sections: &sections,
        dims: [3; 3],
        origin: [-1; 3],
        coords: [0; 3],
    };
    let table = DirectModels {
        models: &input.models.models,
        faces: &input.models.faces,
    };
    let mut sink = CpuSink::default();
    for block in 0..BLOCK_COUNT {
        shared_mesh::mesh_block_tinted(
            &neighborhood,
            &table,
            block,
            &mut sink,
            &shared_mesh::BlockTints {
                colors: &input.tints,
            },
            layer,
        );
    }
    sink
}

#[test]
fn compiled_kernel_translates_to_valid_wgsl() {
    let source = block_shader_source();
    let module = naga::front::wgsl::parse_str(&source).expect("mesher WGSL parse failed");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("mesher WGSL validation failed");
    for entry in ["engine_count", "engine_mesh"] {
        assert!(module.entry_points.iter().any(|point| point.name == entry));
    }
}

#[test]
fn snapshot_preserves_zero_key_halo_layers_and_block_tints() {
    let input = ChunkMeshInput::capture(ivec3(-3, 2, 4), manager(), &Provider { empty: false });
    assert_eq!(
        input.models.state(ChunkBlockState::State(BlockstateKey {
            block: 0,
            augment: 0
        })),
        1
    );
    assert_eq!(input.samples[halo_index(ivec3(-1, 0, 0))][0], 1);
    for (layer, faces) in [(0, 5), (1, 6), (2, 5)] {
        let mesh = reference(&input, layer);
        assert_eq!(mesh.vertices.len(), faces * 4);
        assert_eq!(mesh.indices.len(), faces * 6);
    }
    assert_ne!(input.tints[0], input.tints[1]);
    assert_ne!(
        input.tints[0],
        input.tints[shared_mesh::block_index(4, 5, 6) * 7]
    );
    let empty = ChunkMeshInput::capture(
        IVec3::ZERO,
        input.manager.clone(),
        &Provider { empty: true },
    );
    assert!(reference(&empty, 0).vertices.is_empty());
    assert!(Arc::ptr_eq(&input.models, &empty.models));
}

fn gpu() -> Option<Arc<Gpu>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    Some(Arc::new(Gpu {
        instance,
        adapter,
        device,
        queue,
        surface: Mutex::new(None),
    }))
}

fn read(gpu: &Gpu, source: &wgpu::Buffer, size: u64) -> Vec<u8> {
    if size == 0 {
        return Vec::new();
    }
    let staging = buffer(
        &gpu.device,
        "test readback",
        size,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    let (tx, rx) = mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    staging.unmap();
    bytes
}

fn triangles(vertices: &[[u32; 4]], indices: &[u32]) -> Vec<[[u32; 4]; 3]> {
    let mut triangles = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            [
                vertices[t[0] as usize],
                vertices[t[1] as usize],
                vertices[t[2] as usize],
            ]
        })
        .collect::<Vec<_>>();
    triangles.sort_unstable();
    triangles
}

#[test]
fn gpu_matches_shared_algorithm_for_all_layers_and_empty_updates() {
    let Some(gpu) = gpu() else {
        eprintln!("no GPU adapter: skipping device test");
        return;
    };
    let mut backend = GpuBlockMesher::new(&gpu.device);
    let manager = manager();
    for empty in [false, true] {
        let input = ChunkMeshInput::capture(ivec3(-3, 2, 4), manager.clone(), &Provider { empty });
        let expected = (0..3)
            .map(|layer| reference(&input, layer))
            .collect::<Vec<_>>();
        backend.mesh_section(&gpu, 1, input);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mesh = backend
            .collect(&gpu)
            .pop()
            .expect("count pass did not finish");
        let MeshGeometry::Gpu { vertices, indices } = mesh.geometry else {
            panic!("expected GPU mesh")
        };
        let vbytes = read(
            &gpu,
            &vertices,
            mesh.layers.iter().map(|l| l.vertex_bytes as u64).sum(),
        );
        let ibytes = read(
            &gpu,
            &indices,
            mesh.layers.iter().map(|l| l.index_bytes as u64).sum(),
        );
        let (mut voffset, mut ioffset) = (0, 0);
        for (layer, expected) in mesh.layers.iter().zip(&expected) {
            let vertices = vbytes[voffset..voffset + layer.vertex_bytes as usize]
                .as_chunks::<16>()
                .0
                .iter()
                .map(|v| {
                    std::array::from_fn(|i| {
                        u32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap())
                    })
                })
                .collect::<Vec<_>>();
            let indices = ibytes[ioffset..ioffset + layer.index_bytes as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            assert_eq!(
                triangles(&vertices, &indices),
                triangles(&expected.vertices, &expected.indices)
            );
            voffset += layer.vertex_bytes as usize;
            ioffset += layer.index_bytes as usize;
        }
    }
}

#[test]
fn dense_tables_and_sections_exceed_harness_caps_without_truncation() {
    struct DenseProvider;
    impl BlockStateProvider for DenseProvider {
        fn get_state(&self, pos: IVec3) -> ChunkBlockState {
            if pos.min_element() < 0 || pos.max_element() >= 16 {
                return ChunkBlockState::Air;
            }
            let index = shared_mesh::block_index(pos.x, pos.y, pos.z);
            ChunkBlockState::State(BlockstateKey {
                block: 0,
                augment: if index == BLOCK_COUNT - 1 {
                    8999
                } else {
                    index as u16
                },
            })
        }
        fn get_light_level(&self, _: IVec3) -> LightLevel {
            LightLevel::from_sky_and_block(15, 0)
        }
        fn is_section_empty(&self, _: IVec3) -> bool {
            false
        }
        fn get_block_color(&self, _: IVec3, _: i32) -> u32 {
            panic!("untinted model")
        }
    }
    let variants = (0..9000)
        .map(|_| {
            (
                Vec::new(),
                vec![Arc::new(ModelMesh {
                    layer: RenderLayer::Solid,
                    west: Vec::new(),
                    east: Vec::new(),
                    down: Vec::new(),
                    up: Vec::new(),
                    north: Vec::new(),
                    south: Vec::new(),
                    any: Vec::new(),
                    cull: 0,
                })],
            )
        })
        .collect();
    let manager = Arc::new(BlockManager {
        blocks: vec![Block::Variants(variants)],
        names: vec!["dense".into()],
        mesh_models: Default::default(),
    });
    let input = ChunkMeshInput::capture(IVec3::ZERO, manager, &DenseProvider);
    assert_eq!(input.models.models.len(), 9000);
    let sections = input.sections();
    assert_eq!(sections[13].state_at(0), 1);
    assert_eq!(sections[13].state_at(256), 257);
    assert_eq!(sections[13].state_at(BLOCK_COUNT - 1), 9000);
    assert!(reference(&input, 0).vertices.is_empty());
}
