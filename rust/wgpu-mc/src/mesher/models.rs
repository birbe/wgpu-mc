//! Immutable resource tables and owned provider snapshots.
use super::{BLOCK_COUNT, GpuFace, GpuFluidVisual, GpuModel, SectionInput};
use crate::mc::block::{ChunkBlockState, ModelMesh};
use crate::mc::chunk::BlockStateProvider;
use crate::mc::{Block, BlockManager};
use glam::{IVec3, ivec3};
use std::collections::HashMap;
use std::sync::Arc;

pub struct BlockModels {
    pub models: Box<[GpuModel]>,
    pub faces: Box<[GpuFace]>,
    states: Box<[Box<[u32]>]>,
    tint_masks: Box<[u8]>,
    /// Indexed by [`crate::mc::chunk::FLUID_*`]; static still/flowing/overlay
    /// sprite metadata for the fluid mesher.
    pub fluid_visuals: Box<[GpuFluidVisual]>,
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
                                face.sprite_layer <= 0x3fff,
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
                            // Positions are packed at 1/16-block precision. Detail
                            // geometry that sits a fraction of that above a block
                            // boundary (leaf litter at 0.25 model units, for
                            // example) collapses onto the boundary plane and
                            // z-fights the block face underneath it. Flag those
                            // faces so the shaders can nudge their depth toward
                            // the camera.
                            let depth_bias = {
                                let axis = if face.normal.x.abs() > 0.9 {
                                    Some(0)
                                } else if face.normal.y.abs() > 0.9 {
                                    Some(1)
                                } else if face.normal.z.abs() > 0.9 {
                                    Some(2)
                                } else {
                                    None
                                };
                                axis.is_some_and(|axis| {
                                    let mut on_boundary = true;
                                    let mut off_grid = false;
                                    for vertex in &face.vertices {
                                        let scaled = vertex.position[axis] * 16.0;
                                        let snapped = scaled.round();
                                        if snapped != 0.0 && snapped != 16.0 {
                                            on_boundary = false;
                                        }
                                        if (scaled - snapped).abs() > 0.05 {
                                            off_grid = true;
                                        }
                                    }
                                    on_boundary && off_grid
                                })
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
                                    depth_bias,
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

        // Minecraft's `LeavesBlock.skipRendering` keeps leaf-to-leaf faces in
        // fancy mode. A full-cube leaf model otherwise advertises a cull face
        // on every side, which erases the internal leaf surfaces. Give leaf
        // models no cull mask so their own faces are always meshed; solid
        // neighbours still cull their faces through their own masks.
        for (block_index, name) in manager.names.iter().enumerate() {
            if !name.ends_with("_leaves") {
                continue;
            }
            if let Some(ids) = states.get(block_index) {
                for &id in ids.iter() {
                    if id != 0 {
                        models[id as usize - 1].cull_mask = 0;
                    }
                }
            }
        }
        Self {
            fluid_visuals: build_fluid_visuals(manager),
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

fn build_fluid_visuals(manager: &BlockManager) -> Box<[GpuFluidVisual]> {
    let mut visuals = [GpuFluidVisual::default(); 3];
    for kind in 1..3 {
        let Some(visual) = manager.fluid_visuals[kind] else {
            continue;
        };
        let overlay = visual.overlay;
        visuals[kind] = GpuFluidVisual {
            still_layer: visual.still.index as u32,
            flowing_layer: visual.flowing.index as u32,
            overlay_layer: overlay.map_or(u32::MAX, |sprite| sprite.index as u32),
            render_layer: visual.render_layer as u32,
            flags: u32::from(visual.tint) | 2,
            still_width: visual.still.width as u32,
            still_height: visual.still.height as u32,
            flowing_width: visual.flowing.width as u32,
            flowing_height: visual.flowing.height as u32,
            overlay_width: overlay.map_or(0, |sprite| sprite.width as u32),
            overlay_height: overlay.map_or(0, |sprite| sprite.height as u32),
            _pad: 0,
        };
    }
    Box::new(visuals)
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
                        let fluid_kind = provider.get_fluid(local);
                        let mut fluid_amount = provider.get_fluid_amount(local);
                        // Demo providers predate fluid levels; treat an
                        // unknown amount as a full source block.
                        if fluid_kind != 0 && fluid_amount == 0 {
                            fluid_amount = 8;
                        }
                        let fluid = super::pack_fluid_word(
                            fluid_kind,
                            fluid_amount,
                            provider.get_fluid_flow(local),
                            provider.get_fluid_flags(local),
                        );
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

    pub fn halo_words(&self) -> &[u32] {
        bytemuck::cast_slice(&self.samples)
    }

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
