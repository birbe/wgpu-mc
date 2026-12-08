//! Data model and meshing algorithm shared by the CPU reference and the
//! rust-gpu SPIR-V compute kernel.
//!
//! The algorithm and packed types are dependency-free on purpose: the same
//! source is compiled for the host and, via `mesher-gpu`, for `spirv-unknown-*`.
//!
//! # Layout rules
//!
//! Every type placed in a storage buffer is `#[repr(C)]` and contains only
//! `u32`/`i32` scalars and arrays of them. In particular there are **no**
//! `u8`/`u16`/`f32` struct fields in buffer types:
//!
//! * `u8`/`u16` are not host-shareable in WGSL, which matters because the
//!   macOS/Metal harness converts the kernel's SPIR-V to WGSL through naga.
//! * avoiding vectors also avoids std430/WGSL `vec3` alignment surprises.
//!
//! The real engine vertex (`Vertex` in `render/pipeline.rs`) is *not* used
//! directly in the GPU buffer. Instead [`pack_vertex_words`] emits exactly the
//! same 16 bytes as `Vertex::new(...).bytes()`, as four little-endian `u32`
//! words. [`Vertex`] is provided for the host side so the harness can decode
//! and print the same logical vertex the engine sees.

#![allow(clippy::needless_range_loop)]
#![allow(unexpected_cfgs)]
#[cfg(not(target_arch = "spirv"))]
extern crate alloc;

#[cfg(not(target_arch = "spirv"))]
use alloc::boxed::Box;
#[cfg(not(target_arch = "spirv"))]
use alloc::vec::Vec;

pub const SECTION_DIM: i32 = 16;
pub const BLOCK_COUNT: usize = 4096;
/// Section plus a one-block border on every side (18^3 cells).
pub const HALO_DIM: i32 = SECTION_DIM + 2;
pub const HALO_CELLS: usize = (HALO_DIM * HALO_DIM * HALO_DIM) as usize;
/// Interleaved `(block, fluid, light, fluid tint)` words per halo cell.
pub const HALO_WORDS: usize = HALO_CELLS * 4;
pub const DIR_COUNT: usize = 6;
/// Sentinel used for "no cull face / any face". Matches `ModelMesh::any`.
pub const ANY_FACE: u32 = 6;
pub const NO_TINT: i32 = -1;

/// Host-shareable fluid model entry. Mirrors the data-driven
/// `assets/wgpu_mc/fluid_models.json` table (still/flowing/overlay sprites and
/// dimensions) for the GPU mesher.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct GpuFluidVisual {
    pub still_layer: u32,
    pub flowing_layer: u32,
    /// `u32::MAX` when the fluid has no overlay sprite.
    pub overlay_layer: u32,
    pub render_layer: u32,
    /// Bit 0: apply the biome/block tint.
    pub flags: u32,
    pub still_width: u32,
    pub still_height: u32,
    pub flowing_width: u32,
    pub flowing_height: u32,
    pub overlay_width: u32,
    pub overlay_height: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<GpuFluidVisual>() == 48);

/// Halo fluid word layout: kind (bits 0..3), amount (4..7), flow angle
/// (8..15), flags (16..23). Flow angle is 0..254, or 255 for "no horizontal
/// flow / use the still sprite".
#[inline]
pub const fn pack_fluid_word(kind: u8, amount: u8, flow: u8, flags: u8) -> u32 {
    (kind & 0xf) as u32
        | (((amount & 0xf) as u32) << 4)
        | ((flow as u32) << 8)
        | ((flags as u32) << 16)
}

#[inline]
pub const fn fluid_kind(word: u32) -> u32 {
    word & 0xf
}

#[inline]
pub const fn fluid_amount(word: u32) -> u32 {
    (word >> 4) & 0xf
}

#[inline]
pub const fn fluid_flow(word: u32) -> u32 {
    (word >> 8) & 0xff
}

#[inline]
pub const fn fluid_flags(word: u32) -> u32 {
    (word >> 16) & 0xff
}

/// Vanilla's `FluidState.getOwnHeight() * 16`, rounded to the nearest 1/16
/// block. Amount 8 (a full source block) maps to 14/16; amount 9 (falling) is
/// the full block.
#[inline]
pub const fn fluid_height(amount: u32) -> i32 {
    let amount = if amount > 9 { 9 } else { amount };
    ((amount as i32) * 16 + 4) / 9
}

pub const MAX_PALETTE: usize = 256;
/// Render layers are addressed by a `u8`, so the hard limit is 256.
pub const MAX_RENDER_LAYERS: usize = 256;
/// Hardcoded while the renderer has no named layer list yet. Matches
/// [`crate::mc::chunk::RenderLayer`]: solid, cutout and translucent.
pub const RENDER_LAYER_COUNT: usize = 3;
/// Four u32 words of range data per job and render layer.
pub const PARAMS_PER_JOB: usize = RENDER_LAYER_COUNT * 4;
/// Number of shared full-cube model variants (8 tinted + 56 untinted).
pub const MAX_MODELS: usize = 2048;
pub const MAX_FACES: usize = 16384;
/// One mapping per distinct solid block state seen in the selected world.
pub const MAX_STATE_MAPPINGS: usize = 8192;

pub const VERTEX_WORDS: usize = 4;
pub const VERTICES_PER_FACE: u32 = 4;
pub const INDICES_PER_FACE: u32 = 6;
/// 4096 faces is above the largest real section observed in the demo world
/// (2,772 faces); the old 2048-face cap was too small.
pub const MAX_VERTICES: usize = 32768;
pub const MAX_INDICES: usize = 49152;
pub const MAX_VERTEX_WORDS: usize = MAX_VERTICES * VERTEX_WORDS;

/// Counter buffer indices used by the single-buffer harness kernels.
pub const COUNTER_VERTEX: usize = 0;
pub const COUNTER_INDEX: usize = 1;
pub const COUNTER_FACE: usize = 2;
pub const COUNTER_OVERFLOW: usize = 3;

/// One visible translucent section in the GPU compaction pass. Ranges are
/// measured in `u32` words, exactly like the section allocator.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct TranslucentCopy {
    pub src_vertex_word_start: u32,
    pub src_vertex_words: u32,
    pub src_index_start: u32,
    pub src_index_count: u32,
    pub dst_vertex_word_start: u32,
    pub dst_index_start: u32,
    pub section_x: i32,
    pub section_y: i32,
    pub section_z: i32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<TranslucentCopy>() == 40);

/// One renderer layer's counters for one meshing job. This is also the GPU
/// storage layout, so keep it `repr(C)` and exactly four u32 words.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct LayerCounter {
    pub vertex: u32,
    pub index: u32,
    pub face: u32,
    pub overflow: u32,
}

impl LayerCounter {
    pub const WORDS: usize = 4;

    pub const fn from_words(words: [u32; Self::WORDS]) -> Self {
        Self {
            vertex: words[0],
            index: words[1],
            face: words[2],
            overflow: words[3],
        }
    }

    pub const fn to_words(self) -> [u32; Self::WORDS] {
        [self.vertex, self.index, self.face, self.overflow]
    }
}

pub const ATOMIC_SCOPE_DEVICE: u32 = 1; // spirv_std::memory::Scope::Device
pub const ATOMIC_SEMANTICS_UNIFORM: u32 = 0x40; // Semantics::UNIFORM_MEMORY

/// Direction order matches `mc::direction::Direction`.
pub const DIR_VECTORS: [[i32; 3]; DIR_COUNT] = [
    [-1, 0, 0], // West
    [1, 0, 0],  // East
    [0, -1, 0], // Down
    [0, 1, 0],  // Up
    [0, 0, -1], // North
    [0, 0, 1],  // South
];

pub const OPPOSITE: [u32; DIR_COUNT] = [1, 0, 3, 2, 5, 4];

/// Normal codes exactly as `Vertex::new` encodes them.
pub const NORMAL_CODES: [u32; DIR_COUNT] = [
    1, // West  (-X)
    2, // East  (+X)
    4, // Down  (-Y)
    3, // Up    (+Y)
    6, // North (-Z)
    5, // South (+Z)
];

/// Inverse of [`NORMAL_CODES`] for faces that are not bucketed by direction
/// (partial cubes such as snow layers and slabs). Index 0 means no normal.
pub const NORMAL_VECTORS: [[i32; 3]; 7] = [
    [0, 1, 0],  // 0: none
    [-1, 0, 0], // 1 West
    [1, 0, 0],  // 2 East
    [0, 1, 0],  // 3 Up
    [0, -1, 0], // 4 Down
    [0, 0, 1],  // 5 South
    [0, 0, -1], // 6 North
];

/// CPU `Vertex` equivalent. Only used on the host; see the module docs.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Vertex {
    pub position: [u8; 3],
    pub normal_flags: u8,
    pub uv: [u16; 2],
    pub sprite_layer: u16,
    pub light: u8,
    pub ao: u8,
    pub color: [u8; 3],
    pub padding: u8,
}

impl Vertex {
    pub const LEN: usize = 16;

    pub fn from_words(words: [u32; VERTEX_WORDS]) -> Self {
        let w0 = words[0];
        let w1 = words[1];
        let w2 = words[2];
        let w3 = words[3];
        Self {
            position: [w0 as u8, (w0 >> 8) as u8, (w0 >> 16) as u8],
            normal_flags: (w0 >> 24) as u8,
            uv: [w1 as u16, (w1 >> 16) as u16],
            sprite_layer: w2 as u16,
            light: (w2 >> 16) as u8,
            ao: (w2 >> 24) as u8,
            color: [w3 as u8, (w3 >> 8) as u8, (w3 >> 16) as u8],
            padding: 0,
        }
    }

    pub fn to_words(self) -> [u32; VERTEX_WORDS] {
        [
            self.position[0] as u32
                | (self.position[1] as u32) << 8
                | (self.position[2] as u32) << 16
                | (self.normal_flags as u32) << 24,
            self.uv[0] as u32 | (self.uv[1] as u32) << 16,
            self.sprite_layer as u32 | (self.light as u32) << 16 | (self.ao as u32) << 24,
            self.color[0] as u32 | (self.color[1] as u32) << 8 | (self.color[2] as u32) << 16,
        ]
    }
}

/// One section. `indices` are palette indices (or dense IDs in direct mode),
/// and `light` is the
/// section-feed byte widened to `u32` (sky << 4 | block).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SectionInput {
    pub palette: [u32; MAX_PALETTE],
    /// Palette index per block, indexed by `(y << 8) | (z << 4) | x`, the same
    /// order the JNI section feed uses.
    pub indices: [u32; BLOCK_COUNT],
    /// Packed light nibbles, one per block, widened to u32.
    pub light: [u32; BLOCK_COUNT],
    pub palette_len: u32,
    /// ARGB colour returned by the biome tint provider for tinted faces.
    pub tint_color: u32,
    /// Reserved for a future per-section id transport. The indirect demo uses
    /// `first_instance` instead, so real sprite layers are not packed/limited.
    pub section_id: u32,
    /// One enables direct model IDs in `indices`; zero selects palette mode.
    pub _pad: u32,
}

impl SectionInput {
    /// Dense model IDs in `indices`, bypassing the optional palette. This
    /// represents all 4096 distinct states without a 256-entry palette cap.
    pub const fn direct() -> Self {
        let mut section = Self::air();
        section._pad = 1;
        section
    }

    #[inline]
    pub fn state_at(&self, index: usize) -> u32 {
        let local = self.indices[index];
        if self._pad == 1 {
            local
        } else if local < self.palette_len {
            self.palette[local as usize]
        } else {
            0
        }
    }

    /// Missing-neighbour cell: one air palette entry and full sky light.
    pub const fn air() -> Self {
        Self {
            palette: [0; MAX_PALETTE],
            indices: [0; BLOCK_COUNT],
            light: [0xf0; BLOCK_COUNT],
            palette_len: 1,
            tint_color: 0xffff_ffff,
            section_id: 0,
            _pad: 0,
        }
    }

    pub const fn empty() -> Self {
        Self {
            palette: [0; MAX_PALETTE],
            indices: [0; BLOCK_COUNT],
            light: [0; BLOCK_COUNT],
            palette_len: 0,
            tint_color: 0xffff_ffff,
            section_id: 0,
            _pad: 0,
        }
    }
}

/// A full-block face of a model, flattened to scalars.
///
/// * `positions`: 4 vertices * xyz, in 1/16 block units (0..=16).
/// * `uv`: 4 vertices * (u, v), already in sprite pixels.
/// * `normal_code`: index into [`NORMAL_CODES`] (spirv side stores the code).
/// * `tint_index`: `-1` = untinted, otherwise use the section tint colour.
/// * `cull_face`: 0..=5 = cull against that neighbour, 6 = `any` (never cull).
/// Manually packed 16-byte face record.
///
/// word0: v0 xyz (5 each), v1 xyz (5 each).
/// word1: v2 xyz (5 each), u0 (8), v0 (8).
/// word2: u1 (8), v1 (8), sprite layer (12), tint+1 (3).
/// word3: rotation (2), cull (3), normal (3), skip-AO (1), render layer (2),
///        remaining bits reserved.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuFace {
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
}

impl GpuFace {
    pub const SIZE: usize = 16;

    pub const fn empty() -> Self {
        Self {
            w0: 0,
            w1: 0,
            w2: 0,
            w3: 0,
        }
    }

    /// Packs a (possibly rotated) rectangular face by storing three corners;
    /// the fourth is derived as `v1 + v2 - v0` (parallelogram). UV orientation
    /// is preserved with a 3-bit start/direction mapping.
    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        positions: [i32; 12],
        uv: [u32; 8],
        normal_code: u32,
        tint_index: i32,
        sprite_layer: u32,
        cull_face: u32,
        render_layer: u32,
        _light: [u8; 4],
        _ao: [u8; 4],
        skip_ao: bool,
        depth_bias: bool,
    ) -> Option<Self> {
        let p = |v: usize| -> [u32; 3] {
            [
                positions[v * 3].clamp(0, 16) as u32,
                positions[v * 3 + 1].clamp(0, 16) as u32,
                positions[v * 3 + 2].clamp(0, 16) as u32,
            ]
        };
        let v0 = p(0);
        let v1 = p(1);
        let v2 = p(2);

        // UV rect in the original corner order.
        let mut u0 = 255u32;
        let mut v0uv = 255u32;
        let mut u1 = 0u32;
        let mut v1uv = 0u32;
        for i in 0..4 {
            let u = uv[i * 2].min(255);
            let v = uv[i * 2 + 1].min(255);
            u0 = u0.min(u);
            v0uv = v0uv.min(v);
            u1 = u1.max(u);
            v1uv = v1uv.max(v);
        }
        // Rect corners in quad traversal order:
        // 0=(u0,v0) 1=(u0,v1) 2=(u1,v1) 3=(u1,v0).
        let corner = |u: u32, v: u32| -> u32 {
            let iu = if u0 == u1 || u == u0 { 0 } else { 1 };
            let iv = if v0uv == v1uv || v == v0uv { 0 } else { 1 };
            match (iu, iv) {
                (0, 0) => 0,
                (0, 1) => 1,
                (1, 1) => 2,
                _ => 3,
            }
        };
        let mut rot = 0u32;
        let mut rotated_ok = true;
        for r in 0..4u32 {
            let mut ok = true;
            for i in 0..4u32 {
                let want = corner(uv[i as usize * 2].min(255), uv[i as usize * 2 + 1].min(255));
                if want != (i + r) & 3 {
                    ok = false;
                    break;
                }
            }
            if ok {
                rot = r;
                rotated_ok = true;
                break;
            }
        }
        if !rotated_ok {
            rot = 0;
        }

        let tint = if tint_index < 0 {
            0
        } else {
            ((tint_index as u32) + 1).min(7)
        };

        let w0 =
            v0[0] | (v0[1] << 5) | (v0[2] << 10) | (v1[0] << 15) | (v1[1] << 20) | (v1[2] << 25);
        let w1 = v2[0] | (v2[1] << 5) | (v2[2] << 10) | (u0 << 15) | (v0uv << 23);
        let w2 = u1 | (v1uv << 8) | ((sprite_layer & 0xffff) << 16);
        let w3 = (rot & 3)
            | (((cull_face as u32) & 7) << 2)
            | (((normal_code as u32) & 7) << 5)
            | ((skip_ao as u32) << 8)
            | (((render_layer as u32) & 3) << 9)
            | ((depth_bias as u32) << 11)
            | ((tint & 7) << 12);
        Some(Self { w0, w1, w2, w3 })
    }

    /// Detail faces whose 1/16-block position was rounded onto a block
    /// boundary. The shaders pull these slightly toward the camera to avoid
    /// z-fighting with the full block face underneath them.
    pub fn depth_bias(self) -> bool {
        self.w3 & (1 << 11) != 0
    }

    pub fn positions(self) -> [[i32; 3]; 4] {
        let v0 = [
            (self.w0 & 0x1f) as i32,
            ((self.w0 >> 5) & 0x1f) as i32,
            ((self.w0 >> 10) & 0x1f) as i32,
        ];
        let v1 = [
            ((self.w0 >> 15) & 0x1f) as i32,
            ((self.w0 >> 20) & 0x1f) as i32,
            ((self.w0 >> 25) & 0x1f) as i32,
        ];
        let v2 = [
            (self.w1 & 0x1f) as i32,
            ((self.w1 >> 5) & 0x1f) as i32,
            ((self.w1 >> 10) & 0x1f) as i32,
        ];
        let v3 = [
            (v0[0] + v2[0] - v1[0]).clamp(0, 16),
            (v0[1] + v2[1] - v1[1]).clamp(0, 16),
            (v0[2] + v2[2] - v1[2]).clamp(0, 16),
        ];
        [v0, v1, v2, v3]
    }

    pub fn uvs(self) -> [[u32; 2]; 4] {
        let u0 = (self.w1 >> 15) & 0xff;
        let v0 = (self.w1 >> 23) & 0xff;
        let u1 = self.w2 & 0xff;
        let v1 = (self.w2 >> 8) & 0xff;
        let rot = self.w3 & 3;
        let corners = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
        let mut out = [[0u32; 2]; 4];
        for i in 0..4 {
            out[i] = corners[((i as u32 + rot) & 3) as usize];
        }
        out
    }

    pub fn sprite_layer(self) -> u32 {
        (self.w2 >> 16) & 0xffff
    }

    pub fn tint_index(self) -> i32 {
        let tint = ((self.w3 >> 12) & 7) as i32;
        if tint == 0 { NO_TINT } else { tint - 1 }
    }

    pub fn with_tint_index(mut self, tint_index: i32) -> Self {
        let tint = if tint_index < 0 {
            0
        } else {
            ((tint_index as u32) + 1).min(7)
        };
        self.w3 = (self.w3 & !(7 << 12)) | (tint << 12);
        self
    }

    pub fn cull_face(self) -> u32 {
        (self.w3 >> 2) & 7
    }

    pub fn normal_code(self) -> u32 {
        (self.w3 >> 5) & 7
    }

    pub fn skip_ao(self) -> bool {
        (self.w3 >> 8) & 1 == 1
    }

    pub fn render_layer(self) -> u32 {
        (self.w3 >> 9) & 3
    }

    pub fn with_render_layer(mut self, layer: u32) -> Self {
        self.w3 = (self.w3 & !(3 << 9)) | ((layer & 3) << 9);
        self
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuModel {
    pub face_start: u32,
    pub face_count: u32,
    /// Six bits per render layer: bit `layer * 6 + d` means the model has a
    /// full face in direction `d` on that layer.
    pub cull_mask: u32,
    /// Reserved. Render layers are stored per face in [`GpuFace`] now.
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<GpuModel>() == 16);
const _: () = assert!(core::mem::size_of::<LayerCounter>() == 16);
const _: () = assert!(RENDER_LAYER_COUNT <= MAX_RENDER_LAYERS);

impl GpuModel {
    pub const fn empty() -> Self {
        Self {
            face_start: 0,
            face_count: 0,
            cull_mask: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StateMapping {
    /// Engine block-state key (`BlockstateKey::pack()`); 0 is reserved for air.
    pub state: u32,
    /// Index into `ModelTable::models`, or -1 for air/unknown.
    pub model: i32,
}

impl StateMapping {
    pub const fn empty() -> Self {
        Self {
            state: 0,
            model: -1,
        }
    }
}

/// Host-side per-state model table. `models`/`faces` are heap-sized; there is
/// no fixed-capacity construction limit. The GPU consumes a fixed-stride
/// mirror ([`GpuModelTable`]) so the SPIR-V kernel can stay array-based.
#[cfg(not(target_arch = "spirv"))]
#[repr(C)]
#[derive(Clone)]
pub struct ModelTable {
    pub models: Box<[GpuModel]>,
    pub faces: Box<[GpuFace]>,
    pub mappings: [StateMapping; MAX_STATE_MAPPINGS],
    pub model_count: u32,
    pub face_count: u32,
    pub mapping_count: u32,
    pub _pad: u32,
}

/// SPIR-V-side table layout. Fixed strides are a GPU ABI detail, not a host
/// construction cap.
#[cfg(target_arch = "spirv")]
#[repr(C)]
pub struct ModelTable {
    pub models: [GpuModel; MAX_MODELS],
    pub faces: [GpuFace; MAX_FACES],
    pub mappings: [StateMapping; MAX_STATE_MAPPINGS],
    pub model_count: u32,
    pub face_count: u32,
    pub mapping_count: u32,
    pub _pad: u32,
}

/// Serialized GPU mirror with fixed strides.
#[cfg(not(target_arch = "spirv"))]
#[repr(C)]
pub struct GpuModelTable {
    pub models: [GpuModel; MAX_MODELS],
    pub faces: [GpuFace; MAX_FACES],
    pub mappings: [StateMapping; MAX_STATE_MAPPINGS],
    pub model_count: u32,
    pub face_count: u32,
    pub mapping_count: u32,
    pub _pad: u32,
}

#[cfg(not(target_arch = "spirv"))]
impl ModelTable {
    pub fn empty() -> Self {
        Self {
            models: Box::new([]),
            faces: Box::new([]),
            mappings: [StateMapping::empty(); MAX_STATE_MAPPINGS],
            model_count: 0,
            face_count: 0,
            mapping_count: 0,
            _pad: 0,
        }
    }

    /// Builds a host table from dynamic vectors. `mappings` stays fixed-capacity.
    pub fn from_vecs(
        models: Vec<GpuModel>,
        faces: Vec<GpuFace>,
        mappings: Vec<StateMapping>,
    ) -> Self {
        assert!(
            mappings.len() <= MAX_STATE_MAPPINGS,
            "state mappings exceed MAX_STATE_MAPPINGS={MAX_STATE_MAPPINGS}"
        );
        let mut table = Self::empty();
        table.models = models.into_boxed_slice();
        table.faces = faces.into_boxed_slice();
        for (i, mapping) in mappings.iter().enumerate() {
            table.mappings[i] = *mapping;
        }
        table.model_count = table.models.len() as u32;
        table.face_count = table.faces.len() as u32;
        table.mapping_count = mappings.len() as u32;
        table
    }

    /// Size of the fixed-stride GPU mirror in bytes.
    pub fn gpu_bytes_len() -> usize {
        core::mem::size_of::<GpuModelTable>()
    }

    /// Serializes the heap-sized host table into the fixed-stride GPU layout.
    pub fn gpu_bytes(&self) -> Vec<u8> {
        assert!(
            self.models.len() <= MAX_MODELS,
            "GPU model table capacity exceeded"
        );
        assert!(
            self.faces.len() <= MAX_FACES,
            "GPU face table capacity exceeded"
        );
        assert!(self.mapping_count as usize <= MAX_STATE_MAPPINGS);
        let mut bytes = alloc::vec![0u8; Self::gpu_bytes_len()];
        unsafe {
            let dst = bytes.as_mut_ptr();
            let models_off = core::mem::offset_of!(GpuModelTable, models);
            let faces_off = core::mem::offset_of!(GpuModelTable, faces);
            let mappings_off = core::mem::offset_of!(GpuModelTable, mappings);
            let model_count_off = core::mem::offset_of!(GpuModelTable, model_count);
            core::ptr::copy_nonoverlapping(
                self.models.as_ptr().cast::<u8>(),
                dst.add(models_off),
                self.models.len() * core::mem::size_of::<GpuModel>(),
            );
            core::ptr::copy_nonoverlapping(
                self.faces.as_ptr().cast::<u8>(),
                dst.add(faces_off),
                self.faces.len() * core::mem::size_of::<GpuFace>(),
            );
            core::ptr::copy_nonoverlapping(
                self.mappings.as_ptr().cast::<u8>(),
                dst.add(mappings_off),
                self.mapping_count as usize * core::mem::size_of::<StateMapping>(),
            );
            core::ptr::copy_nonoverlapping(
                (&self.model_count as *const u32).cast::<u8>(),
                dst.add(model_count_off),
                core::mem::size_of::<u32>() * 4,
            );
        }
        bytes
    }
}

/// Output-side sink. The GPU implementation uses atomics; the CPU reference
/// appends to `Vec`s. All culling/lighting/encoding decisions live in
/// [`mesh_block`], so both sides execute the same algorithm.
pub trait MeshSink {
    fn reserve_face(&mut self, layer: u32) -> Option<(u32, u32)>;
    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], layer: u32);
    fn write_index(&mut self, index: u32, value: u32, layer: u32);
}

#[inline]
pub const fn block_index(x: i32, y: i32, z: i32) -> usize {
    ((y << 8) | (z << 4) | x) as usize
}

#[inline]
pub const fn index_to_pos(index: usize) -> [i32; 3] {
    let i = index as i32;
    [i & 15, (i >> 8) & 15, (i >> 4) & 15]
}

#[inline]
fn in_section(p: [i32; 3]) -> bool {
    p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] < 16 && p[1] < 16 && p[2] < 16
}

/// A 3x3x3 (or larger) rectangular view of section inputs. Positions are
/// section-local and may range outside 0..16; missing cells and out-of-grid
/// samples return air with full sky light, never a solid/dark default.
#[derive(Clone, Copy)]
pub struct Neighborhood<'a> {
    pub center: &'a SectionInput,
    /// Whole grid. May be empty for isolated/single-section meshing.
    pub sections: &'a [SectionInput],
    /// Index of the grid's (0,0,0) cell inside `sections`. This lets a batched
    /// dispatch use one flat buffer without slicing it (rust-gpu cannot lower
    /// range slicing of a runtime-sized array).
    pub base: usize,
    /// Grid dimensions in sections, X/Y/Z.
    pub dims: [i32; 3],
    /// Section coordinate of grid cell (0,0,0).
    pub origin: [i32; 3],
    /// Section coordinate of the section being meshed.
    pub coords: [i32; 3],
}

impl<'a> Neighborhood<'a> {
    pub fn single(section: &'a SectionInput) -> Self {
        Self {
            center: section,
            sections: &[],
            base: 0,
            dims: [1, 1, 1],
            origin: [0, 0, 0],
            coords: [0, 0, 0],
        }
    }

    #[inline]
    pub fn center(&self) -> &'a SectionInput {
        self.center
    }

    #[inline]
    pub fn state(&self, p: [i32; 3]) -> u32 {
        let gx = self.coords[0] * 16 + p[0];
        let gy = self.coords[1] * 16 + p[1];
        let gz = self.coords[2] * 16 + p[2];
        let sx = gx.div_euclid(16);
        let sy = gy.div_euclid(16);
        let sz = gz.div_euclid(16);
        let local = [gx - sx * 16, gy - sy * 16, gz - sz * 16];
        if sx == self.coords[0] && sy == self.coords[1] && sz == self.coords[2] {
            return self
                .center
                .state_at(block_index(local[0], local[1], local[2]));
        }
        let x = sx - self.origin[0];
        let y = sy - self.origin[1];
        let z = sz - self.origin[2];
        if x < 0 || y < 0 || z < 0 || x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0;
        }
        let idx = self.base + ((y * self.dims[2] + z) * self.dims[0] + x) as usize;
        if idx >= self.sections.len() {
            return 0;
        }
        let section = &self.sections[idx];
        section.state_at(block_index(local[0], local[1], local[2]))
    }

    #[inline]
    pub fn light(&self, p: [i32; 3]) -> u32 {
        let gx = self.coords[0] * 16 + p[0];
        let gy = self.coords[1] * 16 + p[1];
        let gz = self.coords[2] * 16 + p[2];
        let sx = gx.div_euclid(16);
        let sy = gy.div_euclid(16);
        let sz = gz.div_euclid(16);
        let local = [gx - sx * 16, gy - sy * 16, gz - sz * 16];
        if sx == self.coords[0] && sy == self.coords[1] && sz == self.coords[2] {
            return self.center.light[block_index(local[0], local[1], local[2])];
        }
        let x = sx - self.origin[0];
        let y = sy - self.origin[1];
        let z = sz - self.origin[2];
        if x < 0 || y < 0 || z < 0 || x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0xf0;
        }
        let idx = self.base + ((y * self.dims[2] + z) * self.dims[0] + x) as usize;
        if idx >= self.sections.len() {
            return 0xf0;
        }
        self.sections[idx].light[block_index(local[0], local[1], local[2])]
    }
}

/// The sampling interface used by the mesher. `Neighborhood` addresses a grid
/// of full sections; `HaloNeighborhood` addresses the compact one-block halo a
/// single section actually needs.
pub trait NeighborhoodView {
    fn state(&self, p: [i32; 3]) -> u32;
    /// Fluid model at `p` (0 = none). Separate from the block state so
    /// waterlogged cells can carry both.
    fn fluid_state(&self, p: [i32; 3]) -> u32;
    fn light(&self, p: [i32; 3]) -> u32;
    /// State used for AO/occlusion sampling. Fluid meshing overrides this to
    /// keep AO based on blocks rather than the fluid itself.
    fn occlusion_state(&self, p: [i32; 3]) -> u32;
    fn tint_color(&self) -> u32;
}

impl NeighborhoodView for Neighborhood<'_> {
    #[inline]
    fn state(&self, p: [i32; 3]) -> u32 {
        Neighborhood::state(self, p)
    }

    #[inline]
    fn fluid_state(&self, _p: [i32; 3]) -> u32 {
        0
    }

    #[inline]
    fn light(&self, p: [i32; 3]) -> u32 {
        Neighborhood::light(self, p)
    }

    #[inline]
    fn occlusion_state(&self, p: [i32; 3]) -> u32 {
        Neighborhood::state(self, p)
    }

    #[inline]
    fn tint_color(&self) -> u32 {
        self.center.tint_color
    }
}

/// Index of a section-local position inside an 18^3 halo. Positions outside
/// `-1..=16` on any axis are not part of the halo.
#[inline]
pub const fn halo_index(p: [i32; 3]) -> Option<usize> {
    if p[0] < -1 || p[1] < -1 || p[2] < -1 {
        return None;
    }
    if p[0] > SECTION_DIM || p[1] > SECTION_DIM || p[2] > SECTION_DIM {
        return None;
    }
    Some((((p[1] + 1) * HALO_DIM + p[2] + 1) * HALO_DIM + p[0] + 1) as usize)
}

/// Compact renderer input: one section and its one-block border, as
/// interleaved `(block, fluid, light, fluid tint)` words. This is 18^3 * 16 =
/// 93 KiB per section instead of a 3x3x3 grid of 33 KiB `SectionInput`s.
#[derive(Clone, Copy)]
pub struct HaloNeighborhood<'a> {
    /// `HALO_WORDS` words per section, starting at `base`.
    pub cells: &'a [u32],
    pub base: usize,
    pub tint_color: u32,
}

impl<'a> HaloNeighborhood<'a> {
    #[inline]
    pub fn new(cells: &'a [u32], base: usize, tint_color: u32) -> Self {
        Self {
            cells,
            base,
            tint_color,
        }
    }

    #[inline]
    fn cell(&self, p: [i32; 3]) -> Option<usize> {
        halo_index(p).map(|index| self.base + index * 4)
    }
}

impl NeighborhoodView for HaloNeighborhood<'_> {
    #[inline]
    fn state(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index],
            None => 0,
        }
    }

    #[inline]
    fn fluid_state(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index + 1],
            None => 0,
        }
    }

    #[inline]
    fn light(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index + 2],
            None => 0xf0,
        }
    }

    #[inline]
    fn occlusion_state(&self, p: [i32; 3]) -> u32 {
        self.state(p)
    }

    #[inline]
    fn tint_color(&self) -> u32 {
        self.tint_color
    }
}

/// Fluid view of the halo: `state` reads the fluid model so face culling is
/// fluid-to-fluid, while AO still samples the block words.
#[derive(Clone, Copy)]
pub struct FluidNeighborhood<'a> {
    pub cells: &'a [u32],
    pub base: usize,
}

impl<'a> FluidNeighborhood<'a> {
    #[inline]
    pub fn new(cells: &'a [u32], base: usize) -> Self {
        Self { cells, base }
    }

    #[inline]
    fn cell(&self, p: [i32; 3]) -> Option<usize> {
        halo_index(p).map(|index| self.base + index * 4)
    }
}

impl NeighborhoodView for FluidNeighborhood<'_> {
    #[inline]
    fn state(&self, p: [i32; 3]) -> u32 {
        self.fluid_state(p)
    }

    #[inline]
    fn fluid_state(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index + 1],
            None => 0,
        }
    }

    #[inline]
    fn light(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index + 2],
            None => 0xf0,
        }
    }

    #[inline]
    fn occlusion_state(&self, p: [i32; 3]) -> u32 {
        match self.cell(p) {
            Some(index) => self.cells[index],
            None => 0,
        }
    }

    #[inline]
    fn tint_color(&self) -> u32 {
        0xffff_ffff
    }
}

/// Returns the block-state key for a section-local position; 0 = air/outside.
#[inline]
pub fn block_state(section: &SectionInput, p: [i32; 3]) -> u32 {
    if !in_section(p) {
        return 0;
    }
    section.state_at(block_index(p[0], p[1], p[2]))
}

#[inline]
pub fn block_light(section: &SectionInput, p: [i32; 3]) -> u32 {
    if !in_section(p) {
        return 0xf0; // missing neighbour: air + full sky
    }
    section.light[block_index(p[0], p[1], p[2])]
}

#[inline]
pub fn resolve_model(table: &ModelTable, state: u32) -> i32 {
    if state == 0 {
        return -1;
    }
    let mut i = 0;
    while i < table.mapping_count as usize {
        if table.mappings[i].state == state {
            return table.mappings[i].model;
        }
        i += 1;
    }
    -1
}

/// Colour access is generic so the reference path needs no tint buffer.
pub trait TintSource {
    fn color(&self, block: usize, tint: usize, default: u32) -> u32;
}
pub struct FlatTint;
impl TintSource for FlatTint {
    fn color(&self, _block: usize, _tint: usize, default: u32) -> u32 {
        default
    }
}
pub struct BlockTints<'a> {
    pub colors: &'a [u32],
}
impl TintSource for BlockTints<'_> {
    fn color(&self, block: usize, tint: usize, _default: u32) -> u32 {
        self.colors[block * 7 + tint]
    }
}

/// Model access is independent of the kernel's storage layout. The harness
/// uses state mappings; the renderer supplies dense model IDs in its palettes.
pub trait ModelSource {
    fn model(&self, state: u32) -> Option<GpuModel>;
    fn face(&self, index: usize) -> GpuFace;
}

impl ModelSource for ModelTable {
    fn model(&self, state: u32) -> Option<GpuModel> {
        let index = resolve_model(self, state);
        if index < 0 {
            None
        } else {
            Some(self.models[index as usize])
        }
    }
    fn face(&self, index: usize) -> GpuFace {
        self.faces[index]
    }
}

/// Runtime-sized renderer tables. Zero is air; other palette values are
/// model indices plus one. No state hashing, linear mapping scan or fixed cap.
pub struct DirectModels<'a> {
    pub models: &'a [GpuModel],
    pub faces: &'a [GpuFace],
}

impl ModelSource for DirectModels<'_> {
    fn model(&self, state: u32) -> Option<GpuModel> {
        if state == 0 || state as usize > self.models.len() {
            return None;
        }
        Some(self.models[state as usize - 1])
    }
    fn face(&self, index: usize) -> GpuFace {
        self.faces[index]
    }
}

/// Same rule as the CPU mesher: cull if the neighbour model advertises a full
/// face toward us on the same render layer
/// (`(neighbour.cull >> (layer * 6 + opposite(dir))) & 1`).
#[inline]
pub fn neighbour_culls<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    dir: u32,
    layer: u32
) -> bool {
    let d = DIR_VECTORS[dir as usize];
    let np = [pos[0] + d[0], pos[1] + d[1], pos[2] + d[2]];
    let Some(model) = table.model(neighborhood.state(np)) else {
        return false;
    };
    let layer_bit_offset = layer * 6;
    (model.cull_mask & (1 << (OPPOSITE[dir as usize] + layer_bit_offset))) != 0
}

/// Produces the 16 engine bytes as four u32 words. `local_pos` is in 1/16
/// block units; `block_pos` is the section-local block coordinate.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn pack_vertex_words(
    block_pos: [i32; 3],
    local_pos: [i32; 3],
    normal_code: u32,
    uv: [u32; 2],
    sprite_layer: u32,
    light: u32,
    ao: u32,
    color: u32,
    flow: u32,
    depth_bias: bool,
) -> [u32; VERTEX_WORDS] {
    let sx = block_pos[0] * 16 + local_pos[0];
    let sy = block_pos[1] * 16 + local_pos[1];
    let sz = block_pos[2] * 16 + local_pos[2];

    let mut flags = 0u32;
    if sx == 256 {
        flags |= 1;
    }
    if sy == 256 {
        flags |= 2;
    }
    if sz == 256 {
        flags |= 4;
    }

    let w0 = (sx & 0xff) as u32
        | ((sy & 0xff) as u32) << 8
        | ((sz & 0xff) as u32) << 16
        | ((flags | (normal_code << 3) | ((depth_bias as u32) << 6)) << 24);
    let w1 = (uv[0] & 0xffff) | ((uv[1] & 0xffff) << 16);
    let w2 = (sprite_layer & 0xffff) | ((light & 0xff) << 16) | ((ao & 0xff) << 24);
    // The tint is 0x00RRGGBB; the shader reads the four bytes as RGBA, so
    // store it byte-swapped (little-endian byte 0 must be red).
    let w3 = ((color & 0xff) << 16)
        | (color & 0x00ff_00)
        | ((color >> 16) & 0xff)
        | ((flow & 0xff) << 24);

    [w0, w1, w2, w3]
}

/// Backend-independent meshing of one block, using the supplied neighbourhood
/// for culling and corner light/AO. This wrapper emits all layers and uses the
/// section tint; the renderer supplies per-block tints and a layer filter via
/// `mesh_block_tinted`.
pub fn mesh_block<S: MeshSink, T: ModelSource, N: NeighborhoodView>(
    neighborhood: &N,
    table: &T,
    block: usize,
    sink: &mut S,
) {
    mesh_block_tinted(neighborhood, table, block, sink, &FlatTint, u32::MAX);
}

/// Renderer entry: preserve the provider's colour for every block/tint index,
/// and emit only the requested render layer. `FlatTint` uses the section tint.
pub fn mesh_block_tinted<S: MeshSink, T: ModelSource, C: TintSource, N: NeighborhoodView>(
    neighborhood: &N,
    table: &T,
    block: usize,
    sink: &mut S,
    tints: &C,
    layer: u32,
) {
    let pos = index_to_pos(block);
    let Some(model) = table.model(neighborhood.state(pos)) else {
        return;
    };

    let mut f = 0;
    while f < model.face_count {
        let face = table.face((model.face_start + f) as usize);
        f += 1;

        if layer != u32::MAX && face.render_layer() != layer {
            continue;
        }

        let dir = face.cull_face();
        if dir < DIR_COUNT as u32
            && neighbour_culls(neighborhood, table, pos, dir, face.render_layer())
        {
            continue;
        }

        let Some((vertex_base, index_base)) = sink.reserve_face(face.render_layer()) else {
            // Output is full. The GPU sink sets the overflow flag; stop
            // emitting this section remainder deterministically.
            return;
        };

        let normal_code = if dir < DIR_COUNT as u32 {
            NORMAL_CODES[dir as usize]
        } else {
            face.normal_code()
        };
        let dir_vec = if dir < DIR_COUNT as u32 {
            DIR_VECTORS[dir as usize]
        } else {
            let code = normal_code as usize;
            if code < NORMAL_VECTORS.len() {
                NORMAL_VECTORS[code]
            } else {
                [0, 1, 0]
            }
        };
        let color = if face.tint_index() != NO_TINT {
            tints.color(block, face.tint_index() as usize, neighborhood.tint_color())
        } else {
            0xffff_ffff
        };
        let positions = face.positions();
        let uvs = face.uvs();
        let sprite_layer = face.sprite_layer();
        let skip_ao = face.skip_ao();

        let mut v = 0;
        while v < 4 {
            let lp = positions[v];
            let uv = uvs[v];

            let (light, ao) = if normal_code != 0 && !skip_ao {
                light_and_ao(neighborhood, table, pos, lp, dir_vec)
            } else {
                // Non-directional (e.g. diagonal) faces use flat light at the
                // block and full AO, matching the models that disable AO.
                (neighborhood.light(pos) & 0xff, 3)
            };

            let words = pack_vertex_words(
                pos, lp, normal_code, uv, sprite_layer, light, ao, color, 255, face.depth_bias(),
            );
            sink.write_vertex(vertex_base + v as u32, words, face.render_layer());
            v += 1;
        }

        // Same winding as `bake_layers`: [1, 3, 0, 2, 3, 1].
        const QUAD_INDICES: [u32; 6] = [1, 3, 0, 2, 3, 1];
        let mut i = 0;
        while i < 6 {
            sink.write_index(
                index_base + i as u32,
                vertex_base + QUAD_INDICES[i],
                face.render_layer(),
            );
            i += 1;
        }
    }
}

/// True when the cell's block model is a full cube. Fluids use this to cull
/// faces against solid neighbours without pulling in the block render layer.
#[inline]
fn fluid_block_is_solid<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
) -> bool {
    let Some(model) = table.model(neighborhood.occlusion_state(pos)) else {
        return false;
    };
    (model.cull_mask & 0x3f) == 0x3f
}

/// Vanilla `FluidRenderer.getHeight`: the height of a fluid cell, or -1/0 for
/// solid/air neighbours. Heights are in 1/16 block units.
#[inline]
fn fluid_cell_height<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    kind: u32,
) -> i32 {
    let word = neighborhood.fluid_state(pos);
    if fluid_kind(word) == kind {
        let above = [pos[0], pos[1] + 1, pos[2]];
        if fluid_kind(neighborhood.fluid_state(above)) == kind {
            16
        } else {
            fluid_height(fluid_amount(word))
        }
    } else if fluid_kind(word) != 0 {
        0
    } else if fluid_block_is_solid(neighborhood, table, pos) {
        -1
    } else {
        0
    }
}

#[inline]
fn add_weighted_height(sum: &mut i32, weight: &mut i32, height: i32) {
    if height >= 13 {
        *sum += height * 10;
        *weight += 10;
    } else if height >= 0 {
        *sum += height;
        *weight += 1;
    }
}

/// Vanilla `FluidRenderer.calculateAverageHeight` for one corner.
#[inline]
fn average_fluid_corner(own: i32, a: i32, b: i32, diagonal: i32) -> i32 {
    if a >= 16 || b >= 16 {
        return 16;
    }
    let mut sum = 0;
    let mut weight = 0;
    if a > 0 || b > 0 {
        if diagonal >= 16 {
            return 16;
        }
        add_weighted_height(&mut sum, &mut weight, diagonal);
    }
    add_weighted_height(&mut sum, &mut weight, own);
    add_weighted_height(&mut sum, &mut weight, b);
    add_weighted_height(&mut sum, &mut weight, a);
    if weight == 0 {
        0
    } else {
        (sum + weight / 2) / weight
    }
}

#[inline]
fn fluid_neighbor_open<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    dir: [i32; 3],
    kind: u32,
) -> bool {
    fluid_neighbor_open_with_state(neighborhood, table, pos, dir, kind).0
}

#[inline]
fn fluid_neighbor_open_with_state<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    dir: [i32; 3],
    kind: u32,
) -> (bool, u32, bool) {
    let np = [pos[0] + dir[0], pos[1] + dir[1], pos[2] + dir[2]];
    let same_fluid = fluid_kind(neighborhood.fluid_state(np)) == kind;
    let state = neighborhood.occlusion_state(np);
    let solid = fluid_block_is_solid(neighborhood, table, np);
    (!same_fluid && !solid, state, solid)
}

#[inline]
fn fluid_uvs(width: u32, height: u32) -> [[u32; 2]; 4] {
    [[width, 0], [width, height], [0, height], [0, 0]]
}

/// Side faces use half the flow texture width and a vertical coordinate that
/// follows the fluid's two corner heights, matching FluidRenderer's
/// `getU(0)/getU(0.5)` and `getV((1 - height) * 0.5)` mapping. Side UVs are not
/// rotated by the horizontal flow angle.
#[inline]
fn fluid_side_uv(width: u32, height: u32, h1: i32, h2: i32) -> [[u32; 2]; 4] {
    let half_width = width / 2;
    let half_height = height / 2;
    let v1 = half_height * (16 - h1).max(0) as u32 / 16;
    let v2 = half_height * (16 - h2).max(0) as u32 / 16;
    [[0, half_height], [0, v1], [half_width, v2], [half_width, half_height]]
}

/// Emit one fluid quad. The four positions already contain the slope heights;
/// the winding and UVs match the old fixed-height fluid model.
#[allow(clippy::too_many_arguments)]
fn emit_fluid_face<S: MeshSink, T: ModelSource, N: NeighborhoodView>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    sink: &mut S,
    vertex_base: u32,
    index_base: u32,
    positions: [[i32; 3]; 4],
    uv: [[u32; 2]; 4],
    sprite_layer: u32,
    normal_code: u32,
    dir_vec: [i32; 3],
    color: u32,
    render_layer: u32,
    flow: u32,
    flipped: bool,
) {
    let mut v = 0;
    while v < 4 {
        let lp = positions[v];
        let (light, ao) = light_and_ao(neighborhood, table, pos, lp, dir_vec);
        let words = pack_vertex_words(
            pos,
            lp,
            normal_code,
            uv[v],
            sprite_layer,
            light,
            ao,
            color,
            flow,
            false,
        );
        sink.write_vertex(vertex_base + v as u32, words, render_layer);
        v += 1;
    }

    const QUAD_INDICES: [u32; 6] = [1, 3, 0, 2, 3, 1];
    // Same quad with both triangles reversed, so it faces the opposite way.
    // Used for the underside of a fluid surface (visible from underwater).
    const QUAD_INDICES_FLIPPED: [u32; 6] = [0, 3, 1, 1, 3, 2];
    let indices = if flipped {
        QUAD_INDICES_FLIPPED
    } else {
        QUAD_INDICES
    };
    let mut i = 0;
    while i < 6 {
        sink.write_index(
            index_base + i as u32,
            vertex_base + indices[i],
            render_layer,
        );
        i += 1;
    }
}

/// Mesh a fluid cell with vanilla-style levels and slopes. `FluidNeighborhood`
/// supplies the packed `(model, amount, kind)` word; the model's first face
/// supplies the sprite, render layer and tint index.
pub fn mesh_fluid<S: MeshSink, T: ModelSource, C: TintSource, N: NeighborhoodView>(
    neighborhood: &N,
    table: &T,
    block: usize,
    sink: &mut S,
    tints: &C,
    layer: u32,
    fluid_visuals: &[GpuFluidVisual],
) {
    let pos = index_to_pos(block);
    let word = neighborhood.fluid_state(pos);
    let kind = fluid_kind(word);
    if kind == 0 {
        return;
    }
    let kind_index = kind as usize;
    if kind_index >= fluid_visuals.len() {
        return;
    }
    let visual = fluid_visuals[kind_index];
    // Bit 1 marks a resolved data-driven fluid visual.
    if (visual.flags & 2) == 0 {
        return;
    }
    let render_layer = visual.render_layer;
    if layer != u32::MAX && render_layer != layer {
        return;
    }

    let flow = fluid_flow(word);
    let has_flow = (fluid_flags(word) & 1) != 0 && flow != 255;
    let flow_byte = if has_flow { flow } else { 255 };
    let color = if (visual.flags & 1) != 0 {
        tints.color(block, 0, neighborhood.tint_color())
    } else {
        0xffff_ffff
    };

    let still_uv = fluid_uvs(visual.still_width, visual.still_height);
    let flow_uv = fluid_uvs(visual.flowing_width, visual.flowing_height);

    let above = [pos[0], pos[1] + 1, pos[2]];
    let own = if fluid_kind(neighborhood.fluid_state(above)) == kind {
        16
    } else {
        fluid_height(fluid_amount(word))
    };

    // Vanilla `FluidRenderer`: a cell with the same fluid above is part of a
    // full column and must render as a full 16/16 block; the surface corners
    // are only averaged otherwise.
    let (nw, sw, se, ne) = if own >= 16 {
        (16, 16, 16, 16)
    } else {
        let north = fluid_cell_height(neighborhood, table, [pos[0], pos[1], pos[2] - 1], kind);
        let south = fluid_cell_height(neighborhood, table, [pos[0], pos[1], pos[2] + 1], kind);
        let east = fluid_cell_height(neighborhood, table, [pos[0] + 1, pos[1], pos[2]], kind);
        let west = fluid_cell_height(neighborhood, table, [pos[0] - 1, pos[1], pos[2]], kind);

        (
            average_fluid_corner(
                own,
                north,
                west,
                fluid_cell_height(neighborhood, table, [pos[0] - 1, pos[1], pos[2] - 1], kind),
            ),
            average_fluid_corner(
                own,
                south,
                west,
                fluid_cell_height(neighborhood, table, [pos[0] - 1, pos[1], pos[2] + 1], kind),
            ),
            average_fluid_corner(
                own,
                south,
                east,
                fluid_cell_height(neighborhood, table, [pos[0] + 1, pos[1], pos[2] + 1], kind),
            ),
            average_fluid_corner(
                own,
                north,
                east,
                fluid_cell_height(neighborhood, table, [pos[0] + 1, pos[1], pos[2] - 1], kind),
            ),
        )
    };

    // Top: still surface if the fluid is settled; flowing texture with the
    // flow-angle UV rotation otherwise.
    if fluid_neighbor_open(neighborhood, table, pos, [0, 1, 0], kind) {
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        let (sprite_layer, uv, angle) = if has_flow {
            (visual.flowing_layer, flow_uv, flow_byte)
        } else {
            (visual.still_layer, still_uv, 255)
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [
                [0, nw, 0],
                [0, sw, 16],
                [16, se, 16],
                [16, ne, 0],
            ],
            uv,
            sprite_layer,
            3,
            [0, 1, 0],
            color,
            render_layer,
            angle,
            false,
        );

        // The top face is culled from below. For water, emit a reversed copy
        // at the same spot so the surface is also visible while underwater.
        if kind == 1 {
            let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
                return;
            };
            emit_fluid_face(
                neighborhood,
                table,
                pos,
                sink,
                vertex_base,
                index_base,
                [
                    [0, nw, 0],
                    [0, sw, 16],
                    [16, se, 16],
                    [16, ne, 0],
                ],
                uv,
                sprite_layer,
                3,
                [0, 1, 0],
                color,
                render_layer,
                angle,
                true,
            );
        }
    }

    // Bottom always uses the still material, matching FluidRenderer.
    if fluid_neighbor_open(neighborhood, table, pos, [0, -1, 0], kind) {
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [
                [0, 0, 0],
                [16, 0, 0],
                [16, 0, 16],
                [0, 0, 16],
            ],
            still_uv,
            visual.still_layer,
            4,
            [0, -1, 0],
            color,
            render_layer,
            255,
            false,
        );
    }

    // Side faces use the flowing sprite. The optional overlay sprite is used
    // for non-solid neighbours (glass/leaves), matching vanilla's overlay.
    if fluid_neighbor_open(neighborhood, table, pos, [-1, 0, 0], kind) {
        let (_, neighbor_state, solid) =
            fluid_neighbor_open_with_state(neighborhood, table, pos, [-1, 0, 0], kind);
        let (sprite_layer, uv) = if visual.overlay_layer != u32::MAX
            && neighbor_state != 0
            && !solid
        {
            (
                visual.overlay_layer,
                fluid_side_uv(visual.overlay_width, visual.overlay_height, sw, nw),
            )
        } else {
            (
                visual.flowing_layer,
                fluid_side_uv(visual.flowing_width, visual.flowing_height, sw, nw),
            )
        };
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [[0, 0, 16], [0, sw, 16], [0, nw, 0], [0, 0, 0]],
            uv,
            sprite_layer,
            1,
            [-1, 0, 0],
            color,
            render_layer,
            255,
            false,
        );
    }

    if fluid_neighbor_open(neighborhood, table, pos, [1, 0, 0], kind) {
        let (_, neighbor_state, solid) =
            fluid_neighbor_open_with_state(neighborhood, table, pos, [1, 0, 0], kind);
        let (sprite_layer, uv) = if visual.overlay_layer != u32::MAX
            && neighbor_state != 0
            && !solid
        {
            (
                visual.overlay_layer,
                fluid_side_uv(visual.overlay_width, visual.overlay_height, ne, se),
            )
        } else {
            (
                visual.flowing_layer,
                fluid_side_uv(visual.flowing_width, visual.flowing_height, ne, se),
            )
        };
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [[16, 0, 0], [16, ne, 0], [16, se, 16], [16, 0, 16]],
            uv,
            sprite_layer,
            2,
            [1, 0, 0],
            color,
            render_layer,
            255,
            false,
        );
    }

    if fluid_neighbor_open(neighborhood, table, pos, [0, 0, -1], kind) {
        let (_, neighbor_state, solid) =
            fluid_neighbor_open_with_state(neighborhood, table, pos, [0, 0, -1], kind);
        let (sprite_layer, uv) = if visual.overlay_layer != u32::MAX
            && neighbor_state != 0
            && !solid
        {
            (
                visual.overlay_layer,
                fluid_side_uv(visual.overlay_width, visual.overlay_height, nw, ne),
            )
        } else {
            (
                visual.flowing_layer,
                fluid_side_uv(visual.flowing_width, visual.flowing_height, nw, ne),
            )
        };
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [[0, 0, 0], [0, nw, 0], [16, ne, 0], [16, 0, 0]],
            uv,
            sprite_layer,
            6,
            [0, 0, -1],
            color,
            render_layer,
            255,
            false,
        );
    }

    if fluid_neighbor_open(neighborhood, table, pos, [0, 0, 1], kind) {
        let (_, neighbor_state, solid) =
            fluid_neighbor_open_with_state(neighborhood, table, pos, [0, 0, 1], kind);
        let (sprite_layer, uv) = if visual.overlay_layer != u32::MAX
            && neighbor_state != 0
            && !solid
        {
            (
                visual.overlay_layer,
                fluid_side_uv(visual.overlay_width, visual.overlay_height, se, sw),
            )
        } else {
            (
                visual.flowing_layer,
                fluid_side_uv(visual.flowing_width, visual.flowing_height, se, sw),
            )
        };
        let Some((vertex_base, index_base)) = sink.reserve_face(render_layer) else {
            return;
        };
        emit_fluid_face(
            neighborhood,
            table,
            pos,
            sink,
            vertex_base,
            index_base,
            [[16, 0, 16], [16, se, 16], [0, sw, 16], [0, 0, 16]],
            uv,
            sprite_layer,
            5,
            [0, 0, 1],
            color,
            render_layer,
            255,
            false,
        );
    }
}

/// One corner cell of vanilla's `LightCoordsUtil.smoothBlend`. The face cell
/// (`face`) supplies its light when the corner cell is fully dark, or its sky
/// level when the corner cell has no sky light of its own.
#[inline]
fn smooth_light_cell(cell: u32, face: u32) -> u32 {
    if cell == 0 {
        face
    } else if (cell >> 4) & 0xf == 0 {
        (cell & 0xf) | (face & 0xf0)
    } else {
        cell
    }
}

/// CPU-style AO/light for a block face. Mirrors vanilla's
/// `BlockModelLighter` / `LightCoordsUtil.smoothBlend`: three diagonal
/// occlusion samples plus four light samples around the vertex, with the
/// face-side correction for dark corners. Partial faces (snow layers, slabs)
/// use their real normal so they get AO too.
#[inline]
fn light_and_ao<N: NeighborhoodView, T: ModelSource>(
    neighborhood: &N,
    table: &T,
    pos: [i32; 3],
    lp: [i32; 3],
    dir_vec: [i32; 3],
) -> (u32, u32) {
    // The normal axis always samples on the face's outward side. For partial
    // faces the vertex can sit inside the block (e.g. a snow layer top at
    // 2/16), where the plain `lp == 0` test would pick the wrong side.
    let normal_axis = if dir_vec[0] != 0 {
        0
    } else if dir_vec[1] != 0 {
        1
    } else {
        2
    };
    let mut bias = [0i32; 3];
    let mut i = 0;
    while i < 3 {
        bias[i] = if i == normal_axis {
            dir_vec[i]
        } else if lp[i] == 0 {
            -1
        } else {
            1
        };
        i += 1;
    }
    let axis = [
        dir_vec[0] - bias[0],
        dir_vec[1] - bias[1],
        dir_vec[2] - bias[2],
    ];

    let mut axes = [[0i32; 3]; 2];
    let mut axis_count = 0;
    if axis[0] != 0 {
        axes[axis_count] = [axis[0], 0, 0];
        axis_count += 1;
    }
    if axis[1] != 0 {
        axes[axis_count] = [0, axis[1], 0];
        axis_count += 1;
    }
    if axis[2] != 0 {
        axes[axis_count] = [0, 0, axis[2]];
        axis_count += 1;
    }
    // Defensive fallback; a proper face always yields two axes.
    if axis_count == 0 {
        axes[0] = [0, 1, 0];
        axes[1] = [0, 0, 1];
    } else if axis_count == 1 {
        axes[1] = axes[0];
    }

    let p1 = [pos[0] + bias[0], pos[1] + bias[1], pos[2] + bias[2]];
    let p2 = [p1[0] + axes[0][0], p1[1] + axes[0][1], p1[2] + axes[0][2]];
    let p3 = [p1[0] + axes[1][0], p1[1] + axes[1][1], p1[2] + axes[1][2]];
    let p4 = [
        pos[0] + dir_vec[0],
        pos[1] + dir_vec[1],
        pos[2] + dir_vec[2],
    ];

    // Only full, solid cubes cast ambient occlusion. Treating every non-air
    // block as an occluder darkened grass under plants/leaves and put AO on
    // faces that vanilla leaves lit.
    let occludes = |state: u32| -> u32 {
        table
            .model(state)
            .is_some_and(|model| (model.cull_mask & 0x3f) == 0x3f) as u32
    };
    let b1 = occludes(neighborhood.occlusion_state(p1));
    let b2 = occludes(neighborhood.occlusion_state(p2));
    let b3 = occludes(neighborhood.occlusion_state(p3));

    let mut l1 = neighborhood.light(p1);
    let mut l2 = neighborhood.light(p2);
    let mut l3 = neighborhood.light(p3);
    let l4 = neighborhood.light(p4);

    // Vanilla's `LightCoordsUtil.smoothBlend`: when the cell in front of the
    // face is lit, a fully dark corner cell must not drag the corner down, and
    // a corner cell with no sky light inherits the face cell's sky light. This
    // is what keeps smooth lighting soft at block edges; plain averaging makes
    // the shadows visibly harder/blockier.
    let face_sky = (l4 >> 4) & 0xf;
    let face_block = l4 & 0xf;
    if face_sky > 2 || face_block > 2 {
        l1 = smooth_light_cell(l1, l4);
        l2 = smooth_light_cell(l2, l4);
        l3 = smooth_light_cell(l3, l4);
    }

    let sky = (((l1 >> 4) & 0xf) + ((l2 >> 4) & 0xf) + ((l3 >> 4) & 0xf) + face_sky) / 4;
    let block = ((l1 & 0xf) + (l2 & 0xf) + (l3 & 0xf) + face_block) / 4;
    let light = ((sky & 0xf) << 4) | (block & 0xf);
    let ao = 3 - (b1 + b2 + b3);
    (light & 0xff, ao)
}

// Chunk meshing facade. Providers are sampled on the calling thread, while
// GPU dispatch and scene installation happen on the renderer thread.
#[cfg(not(mesher_shared_only))]
use crate::mc::chunk::{BakedLayer, BlockStateProvider, LayerSizes};
#[cfg(not(mesher_shared_only))]
use crate::mc::{BlockManager, Scene};
#[cfg(not(mesher_shared_only))]
use crate::{Gpu, WmRenderer};
#[cfg(not(mesher_shared_only))]
use glam::IVec3;
#[cfg(not(mesher_shared_only))]
use parking_lot::Mutex;
#[cfg(not(mesher_shared_only))]
use std::collections::HashMap;
#[cfg(not(mesher_shared_only))]
use std::sync::Arc;
#[cfg(not(mesher_shared_only))]
use std::sync::OnceLock;
#[cfg(not(mesher_shared_only))]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Default cap on how many sections may be *started* per frame across all
/// `submit_chunk_updates` calls. Meshing every queued section in one frame
/// stalls the render thread while the world streams in; 32 keeps the GPU
/// batches flowing without a visible hitch.
#[cfg(not(mesher_shared_only))]
pub const DEFAULT_SECTIONS_PER_FRAME: u32 = 32;

/// Per-process mesh budget, overridable with `WGPU_MC_MESH_BUDGET`. Zero or an
/// unparsable value falls back to [`DEFAULT_SECTIONS_PER_FRAME`].
#[cfg(not(mesher_shared_only))]
fn sections_per_frame() -> u32 {
    static BUDGET: OnceLock<u32> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("WGPU_MC_MESH_BUDGET")
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .filter(|&value| value != 0)
            .unwrap_or(DEFAULT_SECTIONS_PER_FRAME)
    })
}

#[cfg(not(mesher_shared_only))]
pub(crate) mod gpu;
#[cfg(not(mesher_shared_only))]
mod models;

#[cfg(not(mesher_shared_only))]
pub use gpu::GpuBlockMesher;
#[cfg(not(mesher_shared_only))]
pub use models::{BlockModels, ChunkMeshInput};

/// Device geometry for one render layer. Each layer owns its output buffers.
#[cfg(not(mesher_shared_only))]
#[derive(Clone)]
pub struct GpuLayerGeometry {
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    /// Byte offsets of this section inside the layer's batch buffers.
    pub vertex_offset: u64,
    pub index_offset: u64,
}

/// A backend can return CPU bytes or device buffers without changing callers.
#[cfg(not(mesher_shared_only))]
pub enum MeshGeometry {
    Cpu(Vec<BakedLayer>),
    Gpu { layers: Vec<GpuLayerGeometry> },
}

#[cfg(not(mesher_shared_only))]
pub struct MeshedSection {
    pub pos: IVec3,
    pub request: u64,
    pub manager: Arc<BlockManager>,
    pub layers: [LayerSizes; 3],
    pub geometry: MeshGeometry,
}

/// Pluggable block meshing backend; [`mesh_block`] contains the
/// backend-independent traversal, culling, lighting and vertex encoding.
#[cfg(not(mesher_shared_only))]
pub trait BlockMesher: Send {
    fn mesh_section(&mut self, gpu: &Gpu, request: u64, input: ChunkMeshInput);
    fn collect(&mut self, gpu: &Gpu) -> Vec<MeshedSection>;
    fn pending(&self) -> usize;
    fn clear(&mut self);
    /// Submit queued sections as one or more GPU batches.
    fn flush(&mut self, _gpu: &Gpu) {}
}

#[cfg(not(mesher_shared_only))]
struct MesherState {
    block: Box<dyn BlockMesher>,
    /// One coalesced update per section. A map avoids the O(queue) rescan that
    /// a VecDeque needed for every incoming update while a world is loading.
    waiting: HashMap<IVec3, (u64, ChunkMeshInput)>,
    latest: HashMap<IVec3, u64>,
    next_request: u64,
    manager: Option<Arc<BlockManager>>,
}

#[cfg(not(mesher_shared_only))]
pub struct Mesher {
    state: Mutex<MesherState>,
    generation: AtomicU64,
    /// Sections still allowed to start in the current frame. Reset by
    /// [`Mesher::begin_frame`] and shared by every `submit_chunk_updates` call
    /// made during that frame.
    budget: AtomicU32,
}

#[cfg(not(mesher_shared_only))]
impl Mesher {
    pub fn new(gpu: &Gpu) -> Self {
        Self::with_block_mesher(Box::new(GpuBlockMesher::new(&gpu.device)))
    }

    pub fn with_block_mesher(block: Box<dyn BlockMesher>) -> Self {
        Self {
            state: Mutex::new(MesherState {
                block,
                waiting: HashMap::new(),
                latest: HashMap::new(),
                next_request: 0,
                manager: None,
            }),
            generation: AtomicU64::new(0),
            budget: AtomicU32::new(sections_per_frame()),
        }
    }

    /// Reset the per-frame section budget. Call exactly once per frame, before
    /// the first [`Mesher::submit_chunk_updates`] of that frame. Offline drains
    /// ([`WmRenderer::finish_chunk_updates`]) reset it per iteration instead.
    pub fn begin_frame(&self) {
        self.budget.store(sections_per_frame(), Ordering::Relaxed);
    }

    pub fn mesh_section(&self, pos: IVec3, wm: &WmRenderer, provider: &impl BlockStateProvider) {
        let generation = self.generation.load(Ordering::Acquire);
        let manager = wm.mc.block_manager.load_full();
        let Some(manager) = manager.as_ref().as_ref() else {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                log::warn!("mesher: section fed before the block manager was published");
            }
            return;
        };
        let mut input = ChunkMeshInput::capture(pos, manager.clone(), provider);
        input.generation = generation;
        let _ = wm.chunk_update_queue.0.send(input);
    }

    /// Forget queued and in-flight meshing for one section that left the world
    /// (the client unloaded its chunk). `collect` only installs results whose
    /// request is still the latest one, so dropping the entry here makes any
    /// already-submitted batch result a no-op.
    pub fn forget_section(&self, pos: IVec3) {
        let mut state = self.state.lock();
        state.waiting.remove(&pos);
        state.latest.remove(&pos);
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
            // A resource reload invalidates the dense model tables. Sections
            // captured for the old generation cannot be reused.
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
            state.waiting.insert(input.pos, (request, input));
        }
        // Poll without waiting: only the count buffer is mapped, and the next
        // frame installs completed work. Old revisions never replace new ones.
        let _ = wm.gpu.device.poll(wgpu::PollType::Poll);
        let collected = state.block.collect(&wm.gpu);
        // All sections installed this frame share one command encoder. The old
        // code submitted one encoder per section, which dominates the render
        // thread once chunks stream in while the player moves.
        let mut copies = None;
        for mesh in collected {
            if !Arc::ptr_eq(&mesh.manager, current)
                || state.latest.get(&mesh.pos) != Some(&mesh.request)
            {
                continue;
            }
            state.latest.remove(&mesh.pos);
            let Some(section) = scene.section_storage.replace_sizes(mesh.pos, &mesh.layers) else {
                continue;
            };
            // The next depth prepass must not reuse the old geometry of a
            // section whose mesh just changed.
            scene.dirty_sections.insert(mesh.pos);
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
                MeshGeometry::Gpu { layers } => {
                    let encoder = copies.get_or_insert_with(|| {
                        wm.gpu.device.create_command_encoder(&Default::default())
                    });
                    for (layer_index, (size, ranges)) in
                        mesh.layers.iter().zip(&section.layers).enumerate()
                    {
                        let Some(ranges) = ranges else {
                            continue;
                        };
                        let Some(layer) = layers.get(layer_index) else {
                            continue;
                        };
                        encoder.copy_buffer_to_buffer(
                            &layer.vertices,
                            layer.vertex_offset,
                            &scene.chunk_buffer.buffer,
                            ranges.vertex_range.start as u64 * 4,
                            size.vertex_bytes as u64,
                        );
                        encoder.copy_buffer_to_buffer(
                            &layer.indices,
                            layer.index_offset,
                            &scene.chunk_buffer.buffer,
                            ranges.index_range.start as u64 * 4,
                            size.index_bytes as u64,
                        );
                    }
                }
            }
        }
        if let Some(encoder) = copies {
            wm.gpu.queue.submit(Some(encoder.finish()));
        }
        // Keep the task-shader section table coherent with what was just
        // installed/removed.
        scene.sync_mesh_shader(wm);
        // Feed the sections closest to the player first. Rebuilds arrive in
        // arbitrary order (and a teleport can queue thousands), so the
        // per-frame budget should fill in nearby terrain before distant
        // chunks.
        let mut candidates = Vec::new();
        if self.budget.load(Ordering::Relaxed) > 0 && state.block.pending() < 8 {
            let section = scene.camera_section_pos;
            let camera = crate::graph::camera_world_position().unwrap_or([
                section.x as f32 * 16.0,
                0.0,
                section.y as f32 * 16.0,
            ]);
            let [cx, cy, cz] = camera;
            candidates.reserve(state.waiting.len());
            for &pos in state.waiting.keys() {
                let dx = (pos.x * 16 + 8) as f32 - cx;
                let dy = (pos.y * 16 + 8) as f32 - cy;
                let dz = (pos.z * 16 + 8) as f32 - cz;
                let distance = (dx * dx + dy * dy + dz * dz) as i64;
                candidates.push(((distance, pos.x, pos.y, pos.z), pos));
            }
            candidates.sort_unstable_by_key(|(key, _)| *key);
        }
        for (_, pos) in candidates {
            // Strict per-frame budget, shared by every submit call this frame.
            if self.budget.load(Ordering::Relaxed) == 0 || state.block.pending() >= 8 {
                break;
            }
            let Some((request, input)) = state.waiting.remove(&pos) else {
                continue;
            };
            if Arc::ptr_eq(&input.manager, current) {
                self.budget.fetch_sub(1, Ordering::Relaxed);
                state.block.mesh_section(&wm.gpu, request, input);
            } else {
                state.latest.remove(&input.pos);
            }
        }
        state.block.flush(&wm.gpu);
    }
}
