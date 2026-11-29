//! Wire formats shared by the Rust side and the WGSL shaders.
//!
//! Keep these layouts boring and explicit. The shaders index the same words, so a
//! change here is a shader change too. The unit tests at the bottom pin the sizes
//! and the bit positions that the shaders depend on.

use bytemuck::{Pod, Zeroable};

use crate::mc::chunk::{CHUNK_SECTION_HEIGHT, CHUNK_WIDTH};

/// Number of decoded block states in one section: 16 x 16 x 16.
pub const SECTION_BLOCKS: usize = CHUNK_WIDTH * CHUNK_WIDTH * CHUNK_SECTION_HEIGHT;

/// 4096 packed light bytes, four per word.
pub const LIGHT_WORDS: usize = SECTION_BLOCKS / 4;

/// One fixed-size slot in the section storage buffer:
/// 4096 block-state ids followed by 1024 packed light words.
pub const SLOT_WORDS: usize = SECTION_BLOCKS + LIGHT_WORDS;

/// Six `u32` words per emitted face. See [`Quad::to_words`].
pub const QUAD_WORDS: usize = 6;

/// Solid, cutout, transparent. Matches `mc::chunk::RenderLayer`.
pub const LAYER_COUNT: u32 = 3;

/// One 4x4x4 tile of blocks per workgroup; 64 workgroups cover a section.
pub const WORKGROUP_SIZE: u32 = 4;
pub const TILES_PER_AXIS: u32 = 16 / WORKGROUP_SIZE;
pub const WORKGROUPS_PER_SECTION: u32 = TILES_PER_AXIS * TILES_PER_AXIS * TILES_PER_AXIS;

/// A 4x4x4 workgroup can emit at most six faces per block.
pub const MAX_QUADS_PER_WORKGROUP: u32 = WORKGROUP_SIZE * WORKGROUP_SIZE * WORKGROUP_SIZE * 6;

/// `block_table` entry. `sprite_layers` are texture-array layers, one per face.
/// The face order is West, East, Down, Up, North, South, matching
/// `mc::direction::Direction`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockEntry {
    pub flags: u32,
    pub sprite_layers: [u32; 6],
    /// 0x00RRGGBB. White for untinted blocks.
    pub tint: u32,
}

impl BlockEntry {
    pub const FLAG_OPAQUE: u32 = 1 << 0;
    pub const FLAG_FULL_CUBE: u32 = 1 << 1;
    pub const FLAG_TINTED: u32 = 1 << 2;
    pub const LAYER_SHIFT: u32 = 3;
    pub const LAYER_MASK: u32 = 0b11 << Self::LAYER_SHIFT;

    pub const WHITE: u32 = 0x00FF_FFFF;

    /// State id 0 is always air in the prototype.
    pub const fn air() -> Self {
        Self {
            flags: 0,
            sprite_layers: [0; 6],
            tint: Self::WHITE,
        }
    }

    /// A full cube. `layer` is 0 solid, 1 cutout, 2 transparent. Only solid
    /// full cubes are opaque for culling; cutout/transparent entries do not cull
    /// their neighbours.
    pub fn full_cube(layer: u32, sprite_layers: [u32; 6], tint: [u8; 3]) -> Self {
        let opaque = if layer == 0 { Self::FLAG_OPAQUE } else { 0 };
        Self {
            flags: opaque | Self::FLAG_FULL_CUBE | ((layer & 0b11) << Self::LAYER_SHIFT),
            sprite_layers,
            tint: pack_rgb(tint),
        }
    }

    pub fn full_cube_simple(layer: u32, sprite: u32, tint: [u8; 3]) -> Self {
        Self::full_cube(layer, [sprite; 6], tint)
    }

    pub fn layer(&self) -> u32 {
        (self.flags & Self::LAYER_MASK) >> Self::LAYER_SHIFT
    }

    pub fn is_opaque(&self) -> bool {
        self.flags & Self::FLAG_OPAQUE != 0
    }

    pub fn is_full_cube(&self) -> bool {
        self.flags & Self::FLAG_FULL_CUBE != 0
    }
}

/// `SectionMeta` table entry. The 3x3x3 neighbour grid stores slot indices in
/// `(dy * 9 + dz * 3 + dx)` order, with `-1` for a missing section.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct SectionMeta {
    /// x, y, z section coordinates and one unused lane. `vec4<i32>` in WGSL so the
    /// offsets match without implicit padding.
    pub origin: [i32; 4],
    pub revision: u32,
    pub slot: u32,
    pub flags: u32,
    /// Bit 0 solid, bit 1 cutout, bit 2 transparent. Zero means "do not mesh".
    pub layer_mask: u32,
    pub neighbor_slots: [i32; 27],
    pub _padding: u32,
}

impl SectionMeta {
    pub const FLAG_ALIVE: u32 = 1 << 0;

    pub fn new(origin: [i32; 3], revision: u32, slot: u32, layer_mask: u32) -> Self {
        Self {
            origin: [origin[0], origin[1], origin[2], 0],
            revision,
            slot,
            flags: Self::FLAG_ALIVE,
            layer_mask,
            neighbor_slots: [-1; 27],
            _padding: 0,
        }
    }
}

/// Uniform parameters for the meshing/finalize passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MeshParams {
    pub active_count: u32,
    pub section_capacity: u32,
    /// Quads per layer, not total.
    pub quad_capacity: u32,
    pub layer_count: u32,
}

/// The 16-byte non-indexed indirect command used by the render pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndirect {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// CPU-side description of one packed quad, kept in lockstep with `mesh.wgsl`.
///
/// Positions are section-local block units (0..=16), which fits in eight bits per
/// axis. The GPU prototype deliberately does not use the existing 1/16-block
/// vertex format; quads are expanded in the render vertex shader.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Quad {
    /// Component-wise minimum corner.
    pub min: [u8; 3],
    /// Component-wise maximum corner. They differ on two axes for a face.
    pub max: [u8; 3],
    /// 0..5, West/East/Down/Up/North/South.
    pub direction: u8,
    pub layer: u8,
    pub sprite_layer: u16,
    /// Packed sky/block nibbles, as in `mc::chunk::LightLevel`.
    pub light: u8,
    /// Four two-bit AO values, corner 0 in bits 0..1.
    pub ao: u8,
    pub uv: [u8; 4],
    pub tint: u32,
    pub section_slot: u32,
}

impl Quad {
    pub fn to_words(&self) -> [u32; QUAD_WORDS] {
        [
            self.min[0] as u32
                | (self.min[1] as u32) << 8
                | (self.min[2] as u32) << 16
                | (self.direction as u32) << 24,
            self.max[0] as u32
                | (self.max[1] as u32) << 8
                | (self.max[2] as u32) << 16
                | (self.layer as u32) << 24,
            self.sprite_layer as u32 | (self.light as u32) << 16 | (self.ao as u32) << 24,
            self.uv[0] as u32
                | (self.uv[1] as u32) << 8
                | (self.uv[2] as u32) << 16
                | (self.uv[3] as u32) << 24,
            self.tint,
            self.section_slot,
        ]
    }
}

/// Section-local block index. `x + z * 16 + y * 256`, also used by `mesh.wgsl`.
pub const fn block_index(x: usize, y: usize, z: usize) -> usize {
    x + z * CHUNK_WIDTH + y * CHUNK_WIDTH * CHUNK_WIDTH
}

pub const fn pack_light(sky: u8, block: u8) -> u8 {
    ((sky & 0xf) << 4) | (block & 0xf)
}

pub const fn pack_rgb(rgb: [u8; 3]) -> u32 {
    ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | rgb[2] as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn packed_layouts_match_the_shaders() {
        assert_eq!(SECTION_BLOCKS, 4096);
        assert_eq!(LIGHT_WORDS, 1024);
        assert_eq!(SLOT_WORDS, 5120);
        assert_eq!(QUAD_WORDS, 6);
        assert_eq!(WORKGROUPS_PER_SECTION, 64);
        assert_eq!(MAX_QUADS_PER_WORKGROUP, 384);
        assert_eq!(size_of::<BlockEntry>(), 32);
        assert_eq!(size_of::<SectionMeta>(), 144);
        assert_eq!(size_of::<MeshParams>(), 16);
        assert_eq!(size_of::<DrawIndirect>(), 16);
    }

    #[test]
    fn block_index_order_matches_the_shader() {
        assert_eq!(block_index(0, 0, 0), 0);
        assert_eq!(block_index(1, 0, 0), 1);
        assert_eq!(block_index(0, 0, 1), 16);
        assert_eq!(block_index(0, 1, 0), 256);
        assert_eq!(block_index(15, 15, 15), 4095);
    }

    #[test]
    fn quad_words_round_trip_through_the_documented_bits() {
        let quad = Quad {
            min: [1, 2, 3],
            max: [4, 5, 6],
            direction: 5,
            layer: 2,
            sprite_layer: 0x1234,
            light: 0xAB,
            ao: 0b11_10_01_00,
            uv: [0, 1, 16, 17],
            tint: 0x112233,
            section_slot: 7,
        };
        let w = quad.to_words();
        assert_eq!(w[0] & 0xff, 1);
        assert_eq!((w[0] >> 8) & 0xff, 2);
        assert_eq!((w[0] >> 16) & 0xff, 3);
        assert_eq!((w[0] >> 24) & 0xff, 5);
        assert_eq!(w[1] & 0xff, 4);
        assert_eq!((w[1] >> 24) & 0xff, 2);
        assert_eq!(w[2] & 0xffff, 0x1234);
        assert_eq!((w[2] >> 16) & 0xff, 0xAB);
        assert_eq!((w[2] >> 24) & 0xff, 0b11_10_01_00);
        assert_eq!(w[3] & 0xff, 0);
        assert_eq!((w[3] >> 8) & 0xff, 1);
        assert_eq!((w[3] >> 16) & 0xff, 16);
        assert_eq!((w[3] >> 24) & 0xff, 17);
        assert_eq!(w[4], 0x112233);
        assert_eq!(w[5], 7);
    }
}
