//! Bulk block-state registration from Minecraft's registry bootstrap.
//!
//! Java sends one payload containing every block state (global id, block name, state
//! key). Rust bakes the block models once and keeps the global-id -> engine-key table
//! so section meshing never has to call back into Java per state.

use std::collections::HashMap;
use std::sync::OnceLock;

use jni::JNIEnv;
use jni::objects::{JClass, JString};
use jni_fn::jni_fn;
use once_cell::sync::Lazy;
use parking_lot::RwLock;
use wgpu_mc::WmRenderer;
use wgpu_mc::mc::block::BlockstateKey;
use wgpu_mc::mc::resource::ResourcePath;
use wgpu_mc::minecraft_assets::schemas::blockstates::multipart::StateValue;
use wgpu_mc::render::pipeline::BLOCK_TEXTURES;

#[derive(Clone, Debug)]
struct BulkState {
    global_id: u32,
    block_name: String,
    state_key: String,
}

static BULK_STATES: Lazy<RwLock<Vec<BulkState>>> = Lazy::new(|| RwLock::new(Vec::new()));
static STATE_KEYS: Lazy<RwLock<HashMap<u32, BlockstateKey>>> =
    Lazy::new(|| RwLock::new(HashMap::new()));
static AIR_GLOBAL_ID: OnceLock<u32> = OnceLock::new();

pub fn state_key(global_id: u32) -> Option<BlockstateKey> {
    STATE_KEYS.read().get(&global_id).copied()
}

pub fn is_air(global_id: u32) -> bool {
    AIR_GLOBAL_ID.get().copied() == Some(global_id)
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn registerBlockStates(mut env: JNIEnv, _class: JClass, payload: JString) {
    let payload: String = env.get_string(&payload).unwrap().into();
    let mut states = BULK_STATES.write();
    states.clear();

    for line in payload.lines() {
        let mut parts = line.splitn(3, '\t');
        let (Some(id), Some(block_name), Some(state_key)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Ok(global_id) = id.parse::<u32>() else {
            continue;
        };
        states.push(BulkState {
            global_id,
            block_name: block_name.to_string(),
            state_key: state_key.to_string(),
        });
    }
}

fn parse_state_key(state_key: &str) -> Vec<(String, StateValue)> {
    state_key
        .split(',')
        .filter(|part| !part.is_empty())
        .filter_map(|part| {
            let mut split = part.splitn(2, '=');
            let key = split.next()?;
            let value = split.next()?;
            Some((
                key.to_string(),
                match value {
                    "true" => StateValue::Bool(true),
                    "false" => StateValue::Bool(false),
                    other => StateValue::String(other.into()),
                },
            ))
        })
        .collect()
}

/// Bake the block models and build the global-id -> engine-key table.
///
/// This is intentionally a bulk operation. It is called once after registry
/// bootstrap (and again after a resource reload if needed).
#[unsafe(no_mangle)]
pub extern "C" fn bake_registry(wm: &WmRenderer) {
    let states = BULK_STATES.read().clone();
    if states.is_empty() {
        return;
    }

    let mut block_names: Vec<String> = Vec::new();
    for state in &states {
        if !block_names.iter().any(|name| name == &state.block_name) {
            block_names.push(state.block_name.clone());
        }
    }

    let blockstates: Vec<(String, ResourcePath)> = block_names
        .iter()
        .map(|name| {
            (
                name.clone(),
                ResourcePath::from(&name[..])
                    .prepend("blockstates/")
                    .append(".json"),
            )
        })
        .collect();

    let mut manager = wm.mc.build_blocks(
        wm,
        blockstates
            .iter()
            .map(|(name, resource)| (name.as_str(), resource)),
    );

    let fallback = manager
        .blocks
        .get_full("minecraft:bedrock")
        .map(|(index, _, _)| index as u16)
        .unwrap_or(0);

    let textures = wm
        .mc
        .texture_manager
        .textures
        .get()
        .expect("textures not initialised");
    let atlas = textures.get(BLOCK_TEXTURES).unwrap();
    let mut keys = STATE_KEYS.write();
    keys.clear();

    for state in &states {
        let key_iter = parse_state_key(&state.state_key);
        let Some((index, _)) = manager
            .blocks
            .get_full(&state.block_name)
            .map(|(i, _, _)| (i, ()))
        else {
            continue;
        };

        let model = manager.get_model_by_key(
            &state.block_name,
            key_iter
                .iter()
                .filter(|(name, _)| name != "waterlogged")
                .map(|(name, value)| (name.as_str(), value)),
            &*wm.mc.resource_provider,
            atlas,
        );

        let key = match model {
            Some((_, augment)) => BlockstateKey {
                block: index as u16,
                augment,
            },
            None => BlockstateKey {
                block: fallback,
                augment: 0,
            },
        };

        if state.block_name == "minecraft:air" {
            let _ = AIR_GLOBAL_ID.set(state.global_id);
        }

        keys.insert(state.global_id, key);
    }

    drop(keys);
    drop(textures);
    wm.mc
        .block_manager
        .store(std::sync::Arc::new(Some(std::sync::Arc::new(manager))));
}
