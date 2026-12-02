//! Immutable resource tables and owned provider snapshots.
use super::{BLOCK_COUNT, GpuFace, GpuModel, SectionInput};
use crate::mc::block::{ChunkBlockState, ModelMesh};
use crate::mc::chunk::BlockStateProvider;
use crate::mc::{Block, BlockManager};
use glam::{IVec3, ivec3};
use std::collections::HashMap;
use std::sync::Arc;

/// Immutable, dense model data built once per resource generation. String and
/// multipart lookups belong to registration, never to the meshing hot path.
pub struct BlockModels {
    pub models: Box<[GpuModel]>,
    pub faces: Box<[GpuFace]>,
    states: Box<[Box<[u32]>]>,
    tint_masks: Box<[u8]>,
}

impl BlockModels {
    pub(crate) fn build(manager: &BlockManager) -> Self {
        let mut models = Vec::new();
        let mut faces = Vec::new();
        let mut states = Vec::new();
        let mut tint_masks = Vec::new();
        let mut seen = HashMap::new();
        for block in &manager.blocks {
            let count = match block {
                Block::Multipart(part) => part.keys.len(),
                Block::Variants(variants) => variants.len(),
            };
            let mut keys = Vec::with_capacity(count);
            for augment in 0..count {
                let Some(mesh) =
                    block.get_model(augment.try_into().expect("too many block variants"), 0)
                else {
                    keys.push(0);
                    continue;
                };
                let id = *seen.entry(Arc::as_ptr(mesh)).or_insert_with(|| {
                    let start = faces.len() as u32;
                    let mut tint_mask = 0;
                    for (dir, group) in mesh_faces(mesh).into_iter().enumerate() {
                        for face in group {
                            assert!(
                                (-1..7).contains(&face.tint_index),
                                "unsupported model tint index"
                            );
                            assert!(
                                face.sprite_layer <= 0xfff,
                                "sprite layer exceeds packed GPU face format"
                            );
                            let mut positions = [0; 12];
                            let mut uv = [0; 8];
                            for (i, vertex) in face.vertices.iter().enumerate() {
                                for axis in 0..3 {
                                    positions[i * 3 + axis] =
                                        (vertex.position[axis] * 16.0).round() as i32;
                                }
                                uv[i * 2] = vertex.tex_coords[0] as u32;
                                uv[i * 2 + 1] = vertex.tex_coords[1] as u32;
                            }
                            let normal = match face.normal.to_array() {
                                [-1.0, 0.0, 0.0] => 1,
                                [1.0, 0.0, 0.0] => 2,
                                [0.0, -1.0, 0.0] => 4,
                                [0.0, 1.0, 0.0] => 3,
                                [0.0, 0.0, -1.0] => 6,
                                [0.0, 0.0, 1.0] => 5,
                                _ => 0,
                            };
                            faces.push(
                                GpuFace::pack(
                                    positions,
                                    uv,
                                    normal,
                                    face.tint_index,
                                    face.sprite_layer,
                                    dir as u32,
                                    face.render_layer as u32,
                                    [0; 4],
                                    [3; 4],
                                    !mesh.any.is_empty(),
                                )
                                .expect("invalid GPU face"),
                            );
                            if face.tint_index >= 0 {
                                tint_mask |= 1 << face.tint_index;
                            }
                        }
                    }
                    let face_count = faces.len() as u32 - start;
                    models.push(GpuModel {
                        face_start: start,
                        face_count,
                        cull_mask: mesh.cull,
                        _pad: 0,
                    });
                    tint_masks.push(tint_mask);
                    models.len() as u32 // model index + 1; zero is always air
                });
                keys.push(id);
            }
            states.push(keys.into_boxed_slice());
        }
        Self {
            models: models.into_boxed_slice(),
            faces: faces.into_boxed_slice(),
            states: states.into_boxed_slice(),
            tint_masks: tint_masks.into_boxed_slice(),
        }
    }

    pub(super) fn state(&self, state: ChunkBlockState) -> u32 {
        match state {
            ChunkBlockState::Air => 0,
            ChunkBlockState::State(key) => self
                .states
                .get(key.block as usize)
                .and_then(|variants| variants.get(key.augment as usize))
                .copied()
                .unwrap_or(0),
        }
    }
}

fn mesh_faces(mesh: &ModelMesh) -> [&[crate::mc::block::BlockModelFace]; 7] {
    [
        &mesh.west,
        &mesh.east,
        &mesh.down,
        &mesh.up,
        &mesh.north,
        &mesh.south,
        &mesh.any,
    ]
}

/// Owned snapshot: the provider (including borrowed JNI memory) is released as
/// soon as this is captured. Only the one-block halo is sampled, not 27 chunks.
pub struct ChunkMeshInput {
    pub pos: IVec3,
    pub manager: Arc<BlockManager>,
    pub models: Arc<BlockModels>,
    pub(super) generation: u64,
    pub(super) samples: Box<[[u32; 2]]>,
    pub(super) tints: Box<[u32]>,
}

impl ChunkMeshInput {
    pub fn capture(
        pos: IVec3,
        manager: Arc<BlockManager>,
        provider: &impl BlockStateProvider,
    ) -> Self {
        let models = manager.mesh_models();
        let mut samples = vec![[0, 0xf0]; 18 * 18 * 18];
        let mut tints = vec![0xffff_ffff; BLOCK_COUNT * 7];
        if !provider.is_section_empty(IVec3::ZERO) {
            for y in -1..=16 {
                for z in -1..=16 {
                    for x in -1..=16 {
                        let local = ivec3(x, y, z);
                        let state = models.state(provider.get_state(local));
                        samples[halo_index(local)] =
                            [state, provider.get_light_level(local).byte as u32];
                        if (0..16).contains(&x)
                            && (0..16).contains(&y)
                            && (0..16).contains(&z)
                            && state != 0
                        {
                            let mask = models.tint_masks[state as usize - 1];
                            for tint in 0..7 {
                                if mask & (1 << tint) != 0 {
                                    tints[super::block_index(x, y, z) * 7 + tint] =
                                        provider.get_block_color(pos * 16 + local, tint as i32);
                                }
                            }
                        }
                    }
                }
            }
        }
        Self {
            pos,
            manager,
            models,
            generation: 0,
            samples: samples.into_boxed_slice(),
            tints: tints.into_boxed_slice(),
        }
    }

    pub fn tints(&self) -> &[u32] {
        &self.tints
    }

    /// Interleaved `(state, light)` words for the compact 18^3 halo. This is
    /// the renderer's GPU upload; `sections()` remains for CPU references.
    pub fn halo_words(&self) -> &[u32] {
        bytemuck::cast_slice(&self.samples)
    }

    /// Materialize the shared algorithm's 3x3x3 section view. All samples
    /// outside the captured one-block halo are air with full sky light.
    pub fn sections(&self) -> Vec<SectionInput> {
        let mut sections = vec![SectionInput::direct(); 27];
        for y in -1i32..=16 {
            for z in -1i32..=16 {
                for x in -1i32..=16 {
                    let section_index = (((y.div_euclid(16) + 1) * 3 + z.div_euclid(16) + 1) * 3
                        + x.div_euclid(16)
                        + 1) as usize;
                    let block =
                        super::block_index(x.rem_euclid(16), y.rem_euclid(16), z.rem_euclid(16));
                    let sample = self.samples[halo_index(ivec3(x, y, z))];
                    sections[section_index].indices[block] = sample[0];
                    sections[section_index].light[block] = sample[1];
                }
            }
        }
        sections
    }
}

pub(super) fn halo_index(p: IVec3) -> usize {
    (((p.y + 1) * 18 + p.z + 1) * 18 + p.x + 1) as usize
}
