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

/// Fluid kind stored in the section halo. Kept as a small integer so the JNI
/// feed and GPU buffers never need to carry a fluid registry table.
pub const FLUID_NONE: u8 = 0;
pub const FLUID_WATER: u8 = 1;
pub const FLUID_LAVA: u8 = 2;

/// Return a [ChunkBlockState] within the provided world coordinates.
pub trait BlockStateProvider {
    fn get_state(&self, pos: IVec3) -> ChunkBlockState;

    fn get_light_level(&self, pos: IVec3) -> LightLevel;

    fn is_section_empty(&self, rel_pos: IVec3) -> bool;

    fn get_block_color(&self, pos: IVec3, tint_index: i32) -> u32;

    /// Fluid occupying this cell, independent of the block state. Waterlogged
    /// blocks therefore report both a block state and [FLUID_WATER].
    fn get_fluid(&self, _pos: IVec3) -> u8 {
        FLUID_NONE
    }

    /// Fluid amount (0..9) for this cell; 0 when not a fluid. 8 is a full
    /// source block, 9 is falling fluid, and 1..7 are flowing levels. The
    /// mesher uses this for vanilla-style surface slopes.
    fn get_fluid_amount(&self, _pos: IVec3) -> u8 {
        0
    }

    /// Quantized horizontal flow angle (0..254) or 255 when the fluid is not
    /// moving horizontally. The mesher chooses still vs flowing sprites and
    /// rotates flow UVs from this.
    fn get_fluid_flow(&self, _pos: IVec3) -> u8 {
        255
    }

    /// Bit 0 is reserved for a falling flag.
    fn get_fluid_flags(&self, _pos: IVec3) -> u8 {
        0
    }

    /// Biome water tint for this cell. Only consulted for fluid cells.
    fn get_fluid_tint(&self, _pos: IVec3) -> u32 {
        0x00ff_ffff
    }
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

pub struct SectionStorage {
    storage: HashMap<IVec3, Section>,
    allocator: RangeAllocator<u32>,
    width: i32,
    capacity_words: u32,
    revision: u64,
}

impl SectionStorage {
    pub fn new(range: u32) -> Self {
        SectionStorage {
            storage: HashMap::new(),
            width: 0,
            allocator: RangeAllocator::new(0..range),
            capacity_words: range,
            revision: 0,
        }
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn clear(&mut self) {
        self.allocator.reset();
        self.storage.clear();
        self.revision += 1;
    }
    pub fn set_width(&mut self, w: i32) {
        self.width = w;
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    /// Words currently reserved in the shared section buffer.
    pub fn allocated_words(&self) -> u64 {
        self.storage
            .values()
            .flat_map(|section| section.layers.iter().flatten())
            .map(|range| {
                (range.vertex_range.end - range.vertex_range.start) as u64
                    + (range.index_range.end - range.index_range.start) as u64
            })
            .sum()
    }

    pub fn capacity_words(&self) -> u64 {
        self.capacity_words as u64
    }

    pub fn trim(&mut self, pos: IVec2) {
        let mut to_remove = vec![];
        // Keep sections well beyond the visible radius. Minecraft does not
        // recompile a section merely because it re-enters the engine's draw
        // range; trimming exactly at the render radius made chunks disappear
        // until the player left the area entirely. Only fall back to the tight
        // radius when the shared buffer is nearly full.
        let allocated = self.allocated_words();
        let nearly_full = allocated * 10 >= self.capacity_words() * 9;
        let radius = self.width + if nearly_full { 2 } else { 8 };
        for (k, section) in &self.storage {
            let dist = (k.xz() - pos).abs();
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
        if !to_remove.is_empty() {
            self.revision += 1;
        }
        to_remove.iter().for_each(|pos| {
            self.storage.remove(pos);
        });
    }
    pub fn replace(&mut self, pos: IVec3, baked_layers: &[BakedLayer]) -> Option<Section> {
        let sizes = baked_layers
            .iter()
            .map(|layer| LayerSizes {
                vertex_bytes: layer.vertices.len() as u32,
                index_bytes: layer.indices.len() as u32,
            })
            .collect::<Vec<_>>();
        self.replace_sizes(pos, &sizes)
    }

    /// Install a section. Returns `None` when the shared buffer cannot satisfy
    /// the allocation; the section is then dropped (its ranges were freed) and
    /// the caller must not draw it.
    pub fn replace_sizes(&mut self, pos: IVec3, sizes: &[LayerSizes]) -> Option<Section> {
        if let Some(previous_section) = self.storage.get(&pos) {
            for layer in &previous_section.layers {
                if let Some(l) = layer.as_ref() {
                    self.allocator.free_range(l.vertex_range.clone());
                    self.allocator.free_range(l.index_range.clone());
                }
            }
        }

        let mut layers: Vec<Option<SectionRanges>> = Vec::with_capacity(sizes.len());
        for layer in sizes {
            if layer.index_bytes == 0 {
                layers.push(None);
                continue;
            }
            let Ok(vertex_range) = self.allocator.allocate_range(layer.vertex_bytes / 4) else {
                self.rollback_layers(&layers);
                self.storage.remove(&pos);
                self.revision += 1;
                log_section_buffer_full(pos);
                return None;
            };
            let Ok(index_range) = self.allocator.allocate_range(layer.index_bytes / 4) else {
                self.allocator.free_range(vertex_range);
                self.rollback_layers(&layers);
                self.storage.remove(&pos);
                self.revision += 1;
                log_section_buffer_full(pos);
                return None;
            };
            layers.push(Some(SectionRanges {
                vertex_range,
                index_range,
            }));
        }

        let section = Section { layers };
        self.storage.insert(pos, section.clone());
        self.revision += 1;
        Some(section)
    }

    fn rollback_layers(&mut self, layers: &[Option<SectionRanges>]) {
        for layer in layers.iter().flatten() {
            self.allocator.free_range(layer.vertex_range.clone());
            self.allocator.free_range(layer.index_range.clone());
        }
    }

    /// Drop every section belonging to the chunk at `chunk` (chunk coordinates)
    /// and free its buffer ranges. Returns the removed section positions so the
    /// caller can cancel any queued meshing work for them.
    pub fn remove_chunk(&mut self, chunk: IVec2) -> Vec<IVec3> {
        let mut removed = Vec::new();
        let mut ranges = Vec::new();
        for (pos, section) in &self.storage {
            if pos.x.div_euclid(16) != chunk.x || pos.z.div_euclid(16) != chunk.y {
                continue;
            }
            removed.push(*pos);
            for layer in section.layers.iter().flatten() {
                ranges.push(layer.vertex_range.clone());
                ranges.push(layer.index_range.clone());
            }
        }
        for range in ranges {
            self.allocator.free_range(range);
        }
        for pos in &removed {
            self.storage.remove(pos);
        }
        if !removed.is_empty() {
            self.revision += 1;
        }
        removed
    }

    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, IVec3, Section> {
        self.storage.iter()
    }

    pub fn get(&self, pos: &IVec3) -> Option<&Section> {
        self.storage.get(pos)
    }
}

fn log_section_buffer_full(pos: IVec3) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static DROPS: AtomicU64 = AtomicU64::new(0);
    let count = DROPS.fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 || count % 500 == 0 {
        log::warn!("section buffer full; {count} sections dropped so far (latest {pos:?})");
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
