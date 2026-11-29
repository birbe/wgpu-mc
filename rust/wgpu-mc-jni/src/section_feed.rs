//! Section data feed from Minecraft 26.3.
//!
//! The first integration path borrows the section arrays directly with JNI critical
//! regions, builds the engine's palette, and runs the existing CPU mesher. The
//! provider is only alive for the duration of the synchronous bake call.

use std::slice;

use glam::ivec3;
use jni::JNIEnv;
use jni::objects::{AutoElements, JByteArray, JClass, JIntArray, ReleaseMode};
use jni::sys::{jint, jsize};
use jni_fn::jni_fn;
use wgpu_mc::mc::block::{BlockstateKey, ChunkBlockState};
use wgpu_mc::mc::chunk::{bake_section, BlockStateProvider, LightLevel};

use crate::RENDERER;

struct SimpleSectionProvider<'a> {
    palette: Vec<BlockstateKey>,
    indices: &'a [jint],
    light: &'a [u8],
}

impl BlockStateProvider for SimpleSectionProvider<'_> {
    fn get_state(&self, pos: glam::IVec3) -> ChunkBlockState {
        if pos.x < 0 || pos.y < 0 || pos.z < 0 || pos.x > 15 || pos.y > 15 || pos.z > 15 {
            return ChunkBlockState::Air;
        }
        let index = ((pos.y << 8) | (pos.z << 4) | pos.x) as usize;
        let Some(local) = self.indices.get(index).copied() else {
            return ChunkBlockState::Air;
        };
        let Some(key) = self.palette.get(local as usize).copied() else {
            return ChunkBlockState::Air;
        };
        if key == *crate::AIR {
            ChunkBlockState::Air
        } else {
            ChunkBlockState::State(key)
        }
    }

    fn get_light_level(&self, pos: glam::IVec3) -> LightLevel {
        let index = ((pos.y << 8) | (pos.z << 4) | pos.x) as usize;
        let packed = self.light.get(index).copied().unwrap_or(0xf0);
        LightLevel::from_sky_and_block(packed >> 4, packed & 0xf)
    }

    fn is_section_empty(&self, _rel_pos: glam::IVec3) -> bool {
        false
    }

    fn get_block_color(&self, _pos: glam::IVec3, _tint_index: i32) -> u32 {
        0xffffffff
    }
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn bakeSectionSimple(
    mut env: JNIEnv,
    _class: JClass,
    x: jint,
    y: jint,
    z: jint,
    palette: JIntArray,
    indices: JIntArray,
    light: JByteArray,
) {
    let Some(wm) = RENDERER.get() else {
        return;
    };

    // TODO: use a single critical region / combined native buffer so these arrays
    // are not copied. The mesher contract is already borrowed; this is the last
    // remaining copy in the section path.
    let palette_raw: Vec<jint> = {
        let elements = unsafe {
            env.get_array_elements(&palette, ReleaseMode::NoCopyBack)
                .unwrap()
        };
        elements.iter().copied().collect()
    };
    let indices_raw: Vec<jint> = {
        let elements = unsafe {
            env.get_array_elements(&indices, ReleaseMode::NoCopyBack)
                .unwrap()
        };
        elements.iter().copied().collect()
    };
    let light_raw: Vec<u8> = {
        let elements = unsafe {
            env.get_array_elements(&light, ReleaseMode::NoCopyBack)
                .unwrap()
        };
        elements.iter().map(|b| *b as u8).collect()
    };

    let palette: Vec<BlockstateKey> = palette_raw
        .iter()
        .map(|id| crate::registry::state_key(*id as u32).unwrap_or(*crate::AIR))
        .collect();

    let provider = SimpleSectionProvider {
        palette,
        indices: &indices_raw,
        light: &light_raw,
    };

    bake_section(ivec3(x, y, z), wm, &provider);
}
