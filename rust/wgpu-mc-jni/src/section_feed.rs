//! Section data feed from Minecraft 26.3.
//!
//! The first integration path borrows the section arrays directly with JNI critical
//! regions and captures an owned neighbourhood for the GPU mesher. The
//! provider is released before asynchronous GPU work starts.

use std::slice;

use glam::ivec3;
use jni::JNIEnv;
use jni::objects::{JByteArray, JClass, ReleaseMode};
use jni::sys::jint;
use jni_fn::jni_fn;
use wgpu_mc::mc::block::ChunkBlockState;
use wgpu_mc::mc::chunk::{BlockStateProvider, LightLevel, bake_section};

use crate::RENDERER;

struct SimpleSectionProvider<'a> {
    palette: Vec<ChunkBlockState>,
    indices: &'a [u8],
    light: &'a [u8],
}

impl BlockStateProvider for SimpleSectionProvider<'_> {
    fn get_state(&self, pos: glam::IVec3) -> ChunkBlockState {
        if pos.x < 0 || pos.y < 0 || pos.z < 0 || pos.x > 15 || pos.y > 15 || pos.z > 15 {
            return ChunkBlockState::Air;
        }
        let index = ((pos.y << 8) | (pos.z << 4) | pos.x) as usize;
        let offset = index * 4;
        let Some(local) = self.indices.get(offset..offset + 4) else {
            return ChunkBlockState::Air;
        };
        let local = u32::from_le_bytes(local.try_into().unwrap()) as usize;
        self.palette
            .get(local)
            .copied()
            .unwrap_or(ChunkBlockState::Air)
    }

    fn get_light_level(&self, pos: glam::IVec3) -> LightLevel {
        if pos.x < 0 || pos.y < 0 || pos.z < 0 || pos.x > 15 || pos.y > 15 || pos.z > 15 {
            return LightLevel::from_sky_and_block(15, 0);
        }
        let index = ((pos.y << 8) | (pos.z << 4) | pos.x) as usize;
        let packed = self.light.get(index).copied().unwrap_or(0xf0);
        LightLevel::from_sky_and_block(packed >> 4, packed & 0xf)
    }

    fn is_section_empty(&self, _rel_pos: glam::IVec3) -> bool {
        false
    }

    fn get_block_color(&self, _pos: glam::IVec3, tint_index: i32) -> u32 {
        // Temporary default grass/foliage tint. Biome colours are not fed yet.
        if tint_index != -1 {
            0x0059bd91
        } else {
            0xffffffff
        }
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

    // One critical region for the complete section payload. The provider borrows
    // these slices for the duration of the synchronous bake call.
    let payload = unsafe {
        env.get_array_elements_critical(&payload, ReleaseMode::NoCopyBack)
            .unwrap()
    };
    let bytes = unsafe { slice::from_raw_parts(payload.as_ptr() as *const u8, payload.len()) };
    if bytes.len() < 12 {
        return;
    }

    let palette_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let index_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let light_count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;

    let palette_start = 12;
    let indices_start = palette_start + palette_len * 4;
    let light_start = indices_start + index_count * 4;
    if light_start + light_count > bytes.len() {
        return;
    }

    let keys = crate::registry::state_keys();
    let palette: Vec<ChunkBlockState> = bytes[palette_start..indices_start]
        .chunks_exact(4)
        .map(|chunk| {
            let id = u32::from_le_bytes(chunk.try_into().unwrap());
            keys.get(id as usize)
                .copied()
                .flatten()
                .map_or(ChunkBlockState::Air, ChunkBlockState::State)
        })
        .collect();

    let provider = SimpleSectionProvider {
        palette,
        indices: &bytes[indices_start..light_start],
        light: &bytes[light_start..light_start + light_count],
    };

    bake_section(ivec3(x, y, z), wm, &provider);
}
