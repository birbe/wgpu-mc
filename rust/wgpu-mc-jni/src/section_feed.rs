//! Section data feed from Minecraft 26.3.
//!
//! Each compile forwards the section plus a one-block halo sampled from the
//! same `RenderSectionRegion` vanilla uses. The halo supplies accurate
//! cross-section face culling and corner light/AO; the per-block tint table is
//! captured from Minecraft's real biome colour sources. The provider copies
//! everything it needs, so the JNI critical region is released before the GPU
//! mesher (and any asynchronous work) starts.

use std::collections::HashMap;
use std::slice;

use glam::{IVec3, ivec3};
use jni::JNIEnv;
use jni::objects::{JByteArray, JClass, ReleaseMode};
use jni::sys::jint;
use jni_fn::jni_fn;
use wgpu_mc::mc::block::ChunkBlockState;
use wgpu_mc::mc::chunk::{BlockStateProvider, LightLevel, bake_section};

use crate::RENDERER;

/// Diagnostic counter for how many sections Minecraft actually asks us to mesh.
static FEEDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const HALO: i32 = 18;
const HALO_CELLS: usize = (HALO * HALO * HALO) as usize;
/// block id, fluid kind, light, padding, fluid tint.
const CELL_BYTES: usize = 12;
const PAYLOAD_MAGIC: u32 = 0x4F4C4148; // "HALO"
const PAYLOAD_VERSION: u32 = 3;

struct HaloSectionProvider {
    states: Vec<ChunkBlockState>,
    fluids: Vec<u8>,
    fluid_flow: Vec<u8>,
    fluid_flags: Vec<u8>,
    light: Vec<u8>,
    /// Per-cell water tint, used only for fluid geometry.
    fluid_tints: Vec<u32>,
    /// `(local_block_index * 7) + tint_index` -> RGB.
    tints: HashMap<u32, u32>,
    empty: bool,
}

impl HaloSectionProvider {
    #[inline]
    fn halo_index(pos: IVec3) -> Option<usize> {
        if pos.x < -1 || pos.y < -1 || pos.z < -1 || pos.x > 16 || pos.y > 16 || pos.z > 16 {
            return None;
        }
        Some((((pos.y + 1) * HALO + pos.z + 1) * HALO + pos.x + 1) as usize)
    }
}

impl BlockStateProvider for HaloSectionProvider {
    fn get_state(&self, pos: IVec3) -> ChunkBlockState {
        Self::halo_index(pos)
            .and_then(|index| self.states.get(index))
            .copied()
            .unwrap_or(ChunkBlockState::Air)
    }

    fn get_light_level(&self, pos: IVec3) -> LightLevel {
        let Some(index) = Self::halo_index(pos) else {
            return LightLevel::from_sky_and_block(15, 0);
        };
        let packed = self.light.get(index).copied().unwrap_or(0xf0);
        LightLevel::from_sky_and_block(packed >> 4, packed & 0xf)
    }

    fn get_fluid(&self, pos: IVec3) -> u8 {
        Self::halo_index(pos)
            .and_then(|index| self.fluids.get(index))
            .map_or(0, |packed| packed & 0xf)
    }

    fn get_fluid_amount(&self, pos: IVec3) -> u8 {
        Self::halo_index(pos)
            .and_then(|index| self.fluids.get(index))
            .map_or(0, |packed| (packed >> 4) & 0xf)
    }

    fn get_fluid_flow(&self, pos: IVec3) -> u8 {
        Self::halo_index(pos)
            .and_then(|index| self.fluid_flow.get(index))
            .copied()
            .unwrap_or(255)
    }

    fn get_fluid_flags(&self, pos: IVec3) -> u8 {
        Self::halo_index(pos)
            .and_then(|index| self.fluid_flags.get(index))
            .copied()
            .unwrap_or(0)
    }

    fn get_fluid_tint(&self, pos: IVec3) -> u32 {
        Self::halo_index(pos)
            .and_then(|index| self.fluid_tints.get(index))
            .copied()
            .unwrap_or(0x00ff_ffff)
    }

    fn is_section_empty(&self, _rel_pos: IVec3) -> bool {
        self.empty
    }

    fn get_block_color(&self, pos: IVec3, tint_index: i32) -> u32 {
        if tint_index < 0 {
            return 0xffff_ffff;
        }
        let x = pos.x.rem_euclid(16);
        let y = pos.y.rem_euclid(16);
        let z = pos.z.rem_euclid(16);
        let local = ((y << 8) | (z << 4) | x) as u32;
        let key = local * 7 + tint_index as u32;
        self.tints.get(&key).copied().unwrap_or(0x0059bd91)
    }
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn bakeSectionSimple(
    mut env: JNIEnv,
    _class: JClass,
    x: jint,
    y: jint,
    z: jint,
    payload: JByteArray,
) {
    let Some(wm) = RENDERER.get() else {
        return;
    };
    let feed = FEEDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if feed % 256 == 0 {
        log::info!("section feed: {feed} sections captured");
    }

    // One critical region for the complete payload. Everything is copied out
    // before the mesher runs, so the provider never outlives this call.
    let payload = unsafe {
        env.get_array_elements_critical(&payload, ReleaseMode::NoCopyBack)
            .unwrap()
    };
    let bytes = unsafe { slice::from_raw_parts(payload.as_ptr() as *const u8, payload.len()) };
    if bytes.len() < 16 {
        return;
    }

    let read_u32 =
        |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    if read_u32(0) != PAYLOAD_MAGIC || read_u32(4) != PAYLOAD_VERSION {
        log::warn!("unsupported section payload header");
        return;
    }
    let cells = read_u32(8) as usize;
    if cells != HALO_CELLS {
        log::warn!("unexpected halo cell count {cells}");
        return;
    }

    let halo_start = 12;
    let halo_end = halo_start + cells * CELL_BYTES;
    let tint_count_offset = halo_end;
    let tint_start = tint_count_offset + 4;
    if tint_start > bytes.len() {
        return;
    }
    let tint_count = read_u32(tint_count_offset) as usize;
    if tint_start + tint_count * 8 > bytes.len() {
        return;
    }

    let keys = crate::registry::state_keys();
    let mut states = Vec::with_capacity(cells);
    let mut fluids = Vec::with_capacity(cells);
    let mut fluid_flow = Vec::with_capacity(cells);
    let mut fluid_flags = Vec::with_capacity(cells);
    let mut light = Vec::with_capacity(cells);
    let mut fluid_tints = Vec::with_capacity(cells);
    for chunk in bytes[halo_start..halo_end].chunks_exact(CELL_BYTES) {
        let id = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let state = keys
            .get(id as usize)
            .copied()
            .flatten()
            .map_or(ChunkBlockState::Air, ChunkBlockState::State);
        states.push(state);
        fluids.push(chunk[4]);
        fluid_flow.push(chunk[6]);
        fluid_flags.push(chunk[7]);
        light.push(chunk[5]);
        fluid_tints.push(u32::from_le_bytes(chunk[8..12].try_into().unwrap()) & 0x00ff_ffff);
    }
    drop(keys);

    let mut tints = HashMap::with_capacity(tint_count);
    for chunk in bytes[tint_start..tint_start + tint_count * 8].chunks_exact(8) {
        let local = u16::from_le_bytes(chunk[0..2].try_into().unwrap()) as u32;
        let tint = chunk[2] as u32;
        let color = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) & 0x00ff_ffff;
        tints.insert(local * 7 + tint, color);
    }

    let mut empty = true;
    for cy in 0..16usize {
        for cz in 0..16usize {
            for cx in 0..16usize {
                let index = (cy << 8) | (cz << 4) | cx;
                if states[index] != ChunkBlockState::Air || fluids[index] != 0 {
                    empty = false;
                }
            }
        }
    }

    let provider = HaloSectionProvider {
        states,
        fluids,
        fluid_flow,
        fluid_flags,
        light,
        fluid_tints,
        tints,
        empty,
    };

    bake_section(ivec3(x, y, z), wm, &provider);
}
