//! Chunk meshing facade. Providers are sampled on the calling thread, while
//! GPU dispatch and scene installation happen on the renderer thread.
use crate::mc::chunk::{BakedLayer, BlockStateProvider, LayerSizes};
use crate::mc::{BlockManager, Scene};
use crate::{Gpu, WmRenderer};
use glam::IVec3;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

mod gpu;
mod models;
#[cfg(test)]
mod tests;

pub use gpu::GpuBlockMesher;
pub use models::{BlockModels, ChunkMeshInput};

/// A backend can return CPU bytes or device buffers without changing callers.
pub enum MeshGeometry {
    Cpu(Vec<BakedLayer>),
    Gpu {
        vertices: wgpu::Buffer,
        indices: wgpu::Buffer,
    },
}

pub struct MeshedSection {
    pub pos: IVec3,
    pub request: u64,
    pub manager: Arc<BlockManager>,
    pub layers: [LayerSizes; 3],
    pub geometry: MeshGeometry,
}

/// Pluggable block meshing backend; `shared_mesh::mesh_block` contains the
/// backend-independent traversal, culling, lighting and vertex encoding.
pub trait BlockMesher: Send {
    fn mesh_section(&mut self, gpu: &Gpu, request: u64, input: ChunkMeshInput);
    fn collect(&mut self, gpu: &Gpu) -> Vec<MeshedSection>;
    fn pending(&self) -> usize;
    fn clear(&mut self);
}

struct MesherState {
    block: Box<dyn BlockMesher>,
    waiting: VecDeque<(u64, ChunkMeshInput)>,
    latest: HashMap<IVec3, u64>,
    next_request: u64,
    manager: Option<Arc<BlockManager>>,
}

pub struct Mesher {
    state: Mutex<MesherState>,
    generation: AtomicU64,
}

impl Mesher {
    pub fn new(gpu: &Gpu) -> Self {
        Self::with_block_mesher(Box::new(GpuBlockMesher::new(&gpu.device)))
    }

    pub fn with_block_mesher(block: Box<dyn BlockMesher>) -> Self {
        Self {
            state: Mutex::new(MesherState {
                block,
                waiting: VecDeque::new(),
                latest: HashMap::new(),
                next_request: 0,
                manager: None,
            }),
            generation: AtomicU64::new(0),
        }
    }

    pub fn mesh_section(&self, pos: IVec3, wm: &WmRenderer, provider: &impl BlockStateProvider) {
        let generation = self.generation.load(Ordering::Acquire);
        let manager = wm.mc.block_manager.load_full();
        let Some(manager) = manager.as_ref().as_ref() else {
            return;
        };
        let mut input = ChunkMeshInput::capture(pos, manager.clone(), provider);
        input.generation = generation;
        let _ = wm.chunk_update_queue.0.send(input);
    }

    /// Invalidate queued, in-flight and concurrently captured work when the
    /// world/scene is cleared, so old sections cannot reappear afterward.
    pub fn clear(&self, wm: &WmRenderer) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        let mut state = self.state.lock();
        for _ in wm.chunk_update_queue.1.try_iter() {}
        state.waiting.clear();
        state.latest.clear();
        state.block.clear();
    }

    pub fn is_idle(&self) -> bool {
        let state = self.state.lock();
        state.waiting.is_empty() && state.block.pending() == 0
    }

    pub fn submit_chunk_updates(&self, wm: &WmRenderer, scene: &mut Scene) {
        let current = wm.mc.block_manager.load_full();
        let Some(current) = current.as_ref().as_ref() else {
            self.clear(wm);
            return;
        };
        let mut state = self.state.lock();
        if state
            .manager
            .as_ref()
            .is_none_or(|previous| !Arc::ptr_eq(previous, current))
        {
            state.waiting.clear();
            state.latest.clear();
            state.block.clear();
            state.manager = Some(current.clone());
        }
        let generation = self.generation.load(Ordering::Acquire);
        for input in wm.chunk_update_queue.1.try_iter() {
            if input.generation != generation || !Arc::ptr_eq(&input.manager, current) {
                continue;
            }
            state.next_request += 1;
            let request = state.next_request;
            state.latest.insert(input.pos, request);
            state
                .waiting
                .retain(|(_, previous)| previous.pos != input.pos);
            state.waiting.push_back((request, input));
        }
        // Poll without waiting: only the count buffer is mapped, and the next
        // frame installs completed work. Old revisions never replace new ones.
        let _ = wm.gpu.device.poll(wgpu::PollType::Poll);
        for mesh in state.block.collect(&wm.gpu) {
            if !Arc::ptr_eq(&mesh.manager, current)
                || state.latest.get(&mesh.pos) != Some(&mesh.request)
            {
                continue;
            }
            state.latest.remove(&mesh.pos);
            let Some(section) = scene.section_storage.replace_sizes(mesh.pos, &mesh.layers) else {
                continue;
            };
            match mesh.geometry {
                MeshGeometry::Cpu(layers) => {
                    for (layer, ranges) in layers.iter().zip(&section.layers) {
                        if let Some(ranges) = ranges {
                            wm.gpu.queue.write_buffer(
                                &scene.chunk_buffer.buffer,
                                ranges.vertex_range.start as u64 * 4,
                                &layer.vertices,
                            );
                            wm.gpu.queue.write_buffer(
                                &scene.chunk_buffer.buffer,
                                ranges.index_range.start as u64 * 4,
                                &layer.indices,
                            );
                        }
                    }
                }
                MeshGeometry::Gpu { vertices, indices } => {
                    let mut encoder = wm.gpu.device.create_command_encoder(&Default::default());
                    let (mut vertex_offset, mut index_offset) = (0, 0);
                    for (size, ranges) in mesh.layers.iter().zip(&section.layers) {
                        if let Some(ranges) = ranges {
                            encoder.copy_buffer_to_buffer(
                                &vertices,
                                vertex_offset,
                                &scene.chunk_buffer.buffer,
                                ranges.vertex_range.start as u64 * 4,
                                size.vertex_bytes as u64,
                            );
                            encoder.copy_buffer_to_buffer(
                                &indices,
                                index_offset,
                                &scene.chunk_buffer.buffer,
                                ranges.index_range.start as u64 * 4,
                                size.index_bytes as u64,
                            );
                        }
                        vertex_offset += size.vertex_bytes as u64;
                        index_offset += size.index_bytes as u64;
                    }
                    wm.gpu.queue.submit(Some(encoder.finish()));
                }
            }
        }
        while state.block.pending() < 8 {
            let Some((request, input)) = state.waiting.pop_front() else {
                break;
            };
            if Arc::ptr_eq(&input.manager, current) {
                state.block.mesh_section(&wm.gpu, request, input);
            } else {
                state.latest.remove(&input.pos);
            }
        }
    }
}
