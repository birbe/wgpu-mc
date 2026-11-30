//! # Everything regarding minecraft chunks
//!
//! This handles storing the state of all blocks in a chunk, as well as baking the chunk mesh
//!
//! # Chunk sections?
//!
//! Minecraft splits chunks into 16-block tall pieces called chunk sections, for
//! rendering purposes.
use glam::{IVec2, IVec3, Vec3Swizzles};
use range_alloc::RangeAllocator;
use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::Range;

use crate::WmRenderer;
use crate::mc::block::ChunkBlockState;

pub const CHUNK_WIDTH: usize = 16;
pub const CHUNK_AREA: usize = CHUNK_WIDTH * CHUNK_WIDTH;
pub const CHUNK_HEIGHT: usize = 384;
pub const CHUNK_SECTION_HEIGHT: usize = 16;
pub const SECTION_VOLUME: usize = CHUNK_AREA * CHUNK_SECTION_HEIGHT;

#[derive(Clone, Copy, Debug)]
pub struct LightLevel {
    pub byte: u8,
}

impl LightLevel {
    pub const fn from_sky_and_block(sky: u8, block: u8) -> Self {
        Self {
            byte: (sky << 4) | (block & 0b1111),
        }
    }

    pub fn get_sky_level(&self) -> u8 {
        self.byte >> 4
    }

    pub fn get_block_level(&self) -> u8 {
        self.byte & 0b1111
    }
}

/// Return a [ChunkBlockState] within the provided world coordinates.
pub trait BlockStateProvider {
    fn get_state(&self, pos: IVec3) -> ChunkBlockState;

    fn get_light_level(&self, pos: IVec3) -> LightLevel;

    fn is_section_empty(&self, rel_pos: IVec3) -> bool;

    fn get_block_color(&self, pos: IVec3, tint_index: i32) -> u32;
}

#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub enum RenderLayer {
    Solid = 0,
    Cutout = 1,
    Transparent = 2,
}

#[derive(Clone)]
pub struct SectionRanges {
    pub vertex_range: Range<u32>,
    pub index_range: Range<u32>,
}

///The struct representing a Chunk section, with various render layers, split into sections
pub struct SectionStorage {
    storage: HashMap<IVec3, Section>,
    allocator: RangeAllocator<u32>,
    width: i32,
}
impl SectionStorage {
    pub fn new(range: u32) -> Self {
        SectionStorage {
            storage: HashMap::new(),
            width: 0,
            allocator: RangeAllocator::new(0..range),
        }
    }
    pub fn clear(&mut self) {
        self.allocator.reset();
        self.storage.clear();
    }
    pub fn set_width(&mut self, w: i32) {
        self.width = w;
    }

    pub fn width(&self) -> i32 {
        self.width
    }
    pub fn trim(&mut self, pos: IVec2) {
        let mut to_remove = vec![];
        for (k, section) in &self.storage {
            let dist = (k.xz() - pos).abs();
            let radius = self.width + 2; //temp fix until proper sync
            if dist.x > radius || dist.y > radius {
                to_remove.push(*k);
                for layer in &section.layers {
                    if let Some(l) = layer.as_ref() {
                        self.allocator.free_range(l.vertex_range.clone());
                        self.allocator.free_range(l.index_range.clone());
                    }
                }
            }
        }
        to_remove.iter().for_each(|pos| {
            self.storage.remove(pos);
        });
    }
    pub fn replace(&mut self, pos: IVec3, baked_layers: &[BakedLayer]) -> Section {
        let sizes = baked_layers
            .iter()
            .map(|layer| LayerSizes {
                vertex_bytes: layer.vertices.len() as u32,
                index_bytes: layer.indices.len() as u32,
            })
            .collect::<Vec<_>>();
        self.replace_sizes(pos, &sizes)
    }

    pub fn replace_sizes(&mut self, pos: IVec3, sizes: &[LayerSizes]) -> Section {
        if let Some(previous_section) = self.storage.get(&pos) {
            for layer in &previous_section.layers {
                if let Some(l) = layer.as_ref() {
                    self.allocator.free_range(l.vertex_range.clone());
                    self.allocator.free_range(l.index_range.clone());
                }
            }
        }
        let section = Section {
            layers: sizes
                .iter()
                .map(|layer| {
                    if layer.index_bytes != 0 {
                        Some(SectionRanges {
                            vertex_range: self
                                .allocator
                                .allocate_range(layer.vertex_bytes / 4)
                                .unwrap(),
                            index_range: self
                                .allocator
                                .allocate_range(layer.index_bytes / 4)
                                .unwrap(),
                        })
                    } else {
                        None
                    }
                })
                .collect(),
        };
        self.storage.insert(pos, section.clone());
        section
    }
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, IVec3, Section> {
        self.storage.iter()
    }
}

#[derive(Clone)]
pub struct Section {
    pub layers: Vec<Option<SectionRanges>>,
}

impl Default for Section {
    fn default() -> Self {
        Self::new()
    }
}

impl Section {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }
}

/// Capture a chunk update while the provider is alive. Geometry is generated
/// asynchronously by the configured block mesher during renderer submission.
pub fn bake_section<Provider: BlockStateProvider>(pos: IVec3, wm: &WmRenderer, bsp: &Provider) {
    wm.mesher.mesh_section(pos, wm, bsp);
}

#[derive(Clone, Default)]
pub struct BakedLayer {
    pub vertices: Vec<u8>,
    pub indices: Vec<u8>,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct LayerSizes {
    pub vertex_bytes: u32,
    pub index_bytes: u32,
}
