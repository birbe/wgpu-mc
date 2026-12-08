//! Bulk block-state registration from Minecraft's registry bootstrap.
//!
//! Java sends one payload containing every block state (global id, block name, state
//! key). Rust bakes the block models once and keeps the global-id -> engine-key table
//! so section meshing never has to call back into Java per state.

use std::sync::OnceLock;

use once_cell::sync::Lazy;
use parking_lot::RwLock;
use wgpu_mc::WmRenderer;
use wgpu_mc::wgpu;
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
static STATE_KEYS: Lazy<RwLock<Vec<Option<BlockstateKey>>>> = Lazy::new(|| RwLock::new(Vec::new()));
static AIR_GLOBAL_ID: OnceLock<u32> = OnceLock::new();

/// Keep this guard while capturing a section so its state IDs and the renderer
/// model generation cannot be interleaved with a resource reload.
pub fn state_keys() -> parking_lot::RwLockReadGuard<'static, Vec<Option<BlockstateKey>>> {
    STATE_KEYS.read()
}

/// The engine's key for `minecraft:air`, resolved from the baked state table.
///
/// Air has no model, so it never appears in the block manager's name table;
/// deriving it from the state map avoids a startup panic.
/// Engine key for a global block-state id.
pub fn state_key(global_id: u32) -> Option<BlockstateKey> {
    STATE_KEYS
        .read()
        .get(global_id as usize)
        .copied()
        .flatten()
}

pub fn air_state_key() -> Option<BlockstateKey> {
    let global_id = AIR_GLOBAL_ID.get().copied()?;
    state_key(global_id)
}

/// Whether the engine has a baked model for this global block-state id.
///
/// The engine skips blockstates it cannot parse (for example custom model
/// loaders). Callers use this to avoid double-rendering those blocks when they
/// also draw a dynamic model through vanilla's model pipeline.
#[unsafe(no_mangle)]
pub extern "C" fn engine_renders_state(global_id: u32) -> u32 {
    u32::from(state_key(global_id).is_some())
}

/// Re-bake the block registry and reload the engine shader graph after
/// Minecraft's resources are available.
///
/// The initial bake runs during `create_device`, before the resource manager can
/// resolve blockstates/models, so it is repeated here once resources are loaded
/// (and again on every resource reload).
#[unsafe(no_mangle)]
pub extern "C" fn reload_engine() -> bool {
    let Some(wm) = crate::RENDERER.get() else {
        log::warn!("reloadEngine called before the renderer was created");
        return false;
    };

    log::info!("re-baking block registry after resource load");
    bake_registry(wm);

    // Minecraft's main render target is RGBA8; the engine pipelines must be
    // built against the format of the pass they record into.
    crate::application::load_shaders(
        wm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Depth32Float,
        wgpu::CompareFunction::GreaterEqual,
        wgpu::FrontFace::Cw,
    );

    let available = crate::RENDER_GRAPH
        .get()
        .map(|graph| graph.lock().has_pipeline("occlusion"))
        .unwrap_or(false);
    log::info!("engine terrain pipeline available after reload: {available}");
    available
}

/// Register Minecraft's block-state table from a UTF-8 byte buffer.
///
/// The host passes the payload as a raw pointer (Panama), so this avoids a JNI
/// string round-trip; the data is copied into `BULK_STATES` before returning.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn register_block_states(payload: *const u8, payload_len: usize) {
    if payload.is_null() {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(payload, payload_len) };
    let Ok(payload) = std::str::from_utf8(bytes) else {
        log::warn!("register_block_states: payload is not UTF-8");
        return;
    };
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
        if block_name == "minecraft:air" {
            let _ = AIR_GLOBAL_ID.set(global_id);
        }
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

    let fallback = manager.block_index("minecraft:bedrock").unwrap_or(0);

    let textures = wm
        .mc
        .texture_manager
        .textures
        .get()
        .expect("textures not initialised");
    let atlas = textures.get(BLOCK_TEXTURES).unwrap();
    let mut keys = STATE_KEYS.write();
    keys.clear();
    keys.resize(
        states
            .iter()
            .map(|state| state.global_id as usize + 1)
            .max()
            .unwrap_or(0),
        None,
    );

    for state in &states {
        let key_iter = parse_state_key(&state.state_key);
        let Some(index) = manager.block_index(&state.block_name) else {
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
                block: index,
                augment,
            },
            None => BlockstateKey {
                block: fallback,
                augment: 0,
            },
        };

        keys[state.global_id as usize] = match state.block_name.as_str() {
            "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air" => None,
            _ => Some(key),
        };
    }

    atlas.upload(wm);
    wm.mc.set_block_manager(manager);
    drop(keys);
}
