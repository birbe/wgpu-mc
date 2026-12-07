//! Immutable resource tables and owned provider snapshots.
use super::{BLOCK_COUNT, GpuFace, GpuModel, SectionInput};
use crate::mc::block::{ChunkBlockState, ModelMesh};
use crate::mc::chunk::{BlockStateProvider, FLUID_LAVA, FLUID_WATER, RenderLayer};
use crate::mc::{Block, BlockManager};
use crate::render::texture_array::Sprite;
use glam::{IVec3, ivec3};
use std::collections::HashMap;
use std::sync::Arc;

/// Fluids use the same packed face format as blocks. A static 14/16-height
/// surface is enough for the first pass; it gives water a visible top surface
/// without needing vanilla's flow-height calculation in the mesher.
const FLUID_HEIGHT: i32 = 14;

/// Immutable, dense model data built once per resource generation. String and
/// multipart lookups belong to registration, never to the meshing hot path.
pub struct BlockModels {
    pub models: Box<[GpuModel]>,
    pub faces: Box<[GpuFace]>,
    states: Box<[Box<[u32]>]>,
    tint_masks: Box<[u8]>,
    /// Indexed by [`crate::mc::chunk::FLUID_*`]; value is a model index + 1,
    /// the same encoding block palette entries use in the section halo.
    fluid_models: [u32; 3],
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
                                    !face.ambient_occlusion,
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
            fluid_models: build_fluid_models(manager, &mut models, &mut faces),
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

    /// Model ID (plus one) for a fluid halo word. Zero means no fluid.
    pub(super) fn fluid(&self, kind: u8) -> u32 {
        self.fluid_models.get(kind as usize).copied().unwrap_or(0)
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

/// Append procedural fluid models to the shared model/face tables. Returns the
/// model index + 1 for each [`crate::mc::chunk::FLUID_*`] kind.
fn build_fluid_models(
    manager: &BlockManager,
    models: &mut Vec<GpuModel>,
    faces: &mut Vec<GpuFace>,
) -> [u32; 3] {
    let fallback = Sprite {
        layer: 0,
        width: 16,
        height: 16,
        render_layer: RenderLayer::Solid,
    };
    let water = manager.fluid_sprites[0].unwrap_or(fallback);
    let lava = manager.fluid_sprites[1].unwrap_or(fallback);
    // Water is translucent in vanilla, lava is opaque.
    let water_layer = RenderLayer::Transparent as u32;
    let lava_layer = RenderLayer::Solid as u32;
    let mut fluid_models = [0u32; 3];
    fluid_models[FLUID_WATER as usize] =
        push_fluid_model(models, faces, water, water_layer, 0);
    fluid_models[FLUID_LAVA as usize] = push_fluid_model(models, faces, lava, lava_layer, -1);
    fluid_models
}

fn push_fluid_model(
    models: &mut Vec<GpuModel>,
    faces: &mut Vec<GpuFace>,
    sprite: Sprite,
    render_layer: u32,
    tint_index: i32,
) -> u32 {
    let h = FLUID_HEIGHT;
    let p000 = [0, 0, 0];
    let p001 = [0, 0, 16];
    let p010 = [0, h, 0];
    let p011 = [0, h, 16];
    let p100 = [16, 0, 0];
    let p101 = [16, 0, 16];
    let p110 = [16, h, 0];
    let p111 = [16, h, 16];

    let u0 = 0u32;
    let v0 = 0u32;
    let u1 = sprite.width as u32;
    let v1 = sprite.height as u32;
    // Same corner order as `ModelMesh::bake`; GpuFace::pack recovers the UV
    // rotation from these four corners.
    let uv = [u1, v0, u1, v1, u0, v1, u0, v0];

    let start = faces.len() as u32;
    let mut add = |positions: [[i32; 3]; 4], normal: u32, cull: u32| {
        let mut flat = [0i32; 12];
        for (i, position) in positions.iter().enumerate() {
            flat[i * 3..i * 3 + 3].copy_from_slice(position);
        }
        faces.push(
            GpuFace::pack(
                flat,
                uv,
                normal,
                tint_index,
                sprite.layer as u32,
                cull,
                render_layer,
                [0; 4],
                [3; 4],
                false,
            )
            .expect("invalid fluid face"),
        );
    };

    // Direction order matches DIR_VECTORS/NORMAL_CODES: W, E, D, U, N, S.
    add([p001, p011, p010, p000], 1, 0); // west
    add([p100, p110, p111, p101], 2, 1); // east
    add([p000, p100, p101, p001], 4, 2); // down
    add([p010, p011, p111, p110], 3, 3); // up
    add([p000, p010, p110, p100], 6, 4); // north
    add([p101, p111, p011, p001], 5, 5); // south

    let face_count = faces.len() as u32 - start;
    models.push(GpuModel {
        face_start: start,
        face_count,
        // Fluid faces are full sides of the same fluid; mark every direction
        // so adjacent fluid cells cull against each other.
        cull_mask: 0x3f << (render_layer * 6),
        _pad: 0,
    });
    models.len() as u32
}

/// Owned snapshot: the provider (including borrowed JNI memory) is released as
/// soon as this is captured. Only the one-block halo is sampled, not 27 chunks.
pub struct ChunkMeshInput {
    pub pos: IVec3,
    pub manager: Arc<BlockManager>,
    pub models: Arc<BlockModels>,
    pub(super) generation: u64,
    /// `[block model, fluid model, light, fluid tint]` per halo cell.
    pub(super) samples: Box<[[u32; 4]]>,
    pub(super) tints: Box<[u32]>,
}

impl ChunkMeshInput {
    pub fn capture(
        pos: IVec3,
        manager: Arc<BlockManager>,
        provider: &impl BlockStateProvider,
    ) -> Self {
        let models = manager.mesh_models();
        let mut samples = vec![[0, 0, 0xf0, 0x00ff_ffff]; 18 * 18 * 18];
        let mut tints = vec![0xffff_ffff; BLOCK_COUNT * 7];
        if !provider.is_section_empty(IVec3::ZERO) {
            for y in -1..=16 {
                for z in -1..=16 {
                    for x in -1..=16 {
                        let local = ivec3(x, y, z);
                        let state = models.state(provider.get_state(local));
                        let fluid = models.fluid(provider.get_fluid(local));
                        let light = provider.get_light_level(local).byte as u32;
                        let fluid_tint = provider.get_fluid_tint(local) & 0x00ff_ffff;
                        samples[halo_index(local)] = [state, fluid, light, fluid_tint];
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
                    sections[section_index].light[block] = sample[2];
                }
            }
        }
        sections
    }
}

pub(super) fn halo_index(p: IVec3) -> usize {
    (((p.y + 1) * 18 + p.z + 1) * 18 + p.x + 1) as usize
}
