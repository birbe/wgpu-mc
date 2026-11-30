//! Real Minecraft block-state/model baking for the GPU table.
//!
//! This is a trimmed copy of the engine's `mc/block.rs` + multipart logic
//! (`mc/mod.rs`) so the harness can reuse the exact model semantics without
//! pulling the whole `wgpu-mc` renderer into the experiment. It uses the same
//! `minecraft-assets` schemas and `ModelResolver`.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use glam::{Mat3, Vec3, vec3};
use minecraft_assets::api::ModelResolver;
use minecraft_assets::schemas;
use minecraft_assets::schemas::blockstates::ModelProperties;
use minecraft_assets::schemas::blockstates::multipart::StateValue;

use shared_mesh::{ANY_FACE, GpuFace, GpuModel, ModelTable, NORMAL_CODES, StateMapping};

// ---------------------------------------------------------------------------
// Resource provider / asset store
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct ResourcePath(pub String);

impl ResourcePath {
    pub fn append(&self, a: &str) -> Self {
        Self(format!("{}{}", self.0, a))
    }
    pub fn prepend(&self, a: &str) -> Self {
        let mut split = self.0.split(':');
        Self(format!(
            "{}:{}{}",
            split.next().unwrap_or("minecraft"),
            a,
            split.next().unwrap_or("")
        ))
    }
}

impl From<&str> for ResourcePath {
    fn from(s: &str) -> Self {
        if s.contains(':') {
            Self(s.to_string())
        } else {
            Self(format!("minecraft:{s}"))
        }
    }
}

impl From<&String> for ResourcePath {
    fn from(s: &String) -> Self {
        Self::from(s.as_str())
    }
}

pub trait ResourceProvider: Send + Sync {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>>;
    fn get_string(&self, id: &ResourcePath) -> Option<String> {
        String::from_utf8(self.get_bytes(id)?).ok()
    }
}

pub struct AssetStore {
    files: HashMap<String, Vec<u8>>,
    pub source: String,
}

const AUTO_JARS: &[&str] = &[
    "/Users/river/.gradle/caches/fabric-loom/26.3/minecraft-client.jar",
    "/Users/river/.gradle/caches/fabric-loom/26.2/minecraft-client.jar",
];

impl AssetStore {
    pub fn auto_detect() -> Result<Self, String> {
        for p in AUTO_JARS {
            if Path::new(p).exists() {
                return Self::open(Path::new(p));
            }
        }
        Err(format!(
            "could not find Minecraft assets. Tried explicit jars: {}. Pass --assets <client.jar|assets-dir>.",
            AUTO_JARS.join(", ")
        ))
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_file() {
            Self::from_jar(path)
        } else if path.is_dir() {
            Self::from_dir(path)
        } else {
            Err(format!("assets path does not exist: {}", path.display()))
        }
    }

    fn from_jar(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut zip =
            zip::ZipArchive::new(file).map_err(|e| format!("open zip {}: {e}", path.display()))?;
        let mut files = HashMap::new();
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| format!("zip entry {i}: {e}"))?;
            let name = entry
                .name()
                .map_err(|e| format!("zip entry name {i}: {e}"))?
                .to_string();
            if !(name.starts_with("assets/minecraft/blockstates/")
                || name.starts_with("assets/minecraft/models/")
                || name.starts_with("assets/minecraft/textures/"))
            {
                continue;
            }
            if !(name.ends_with(".json") || name.ends_with(".png")) {
                continue;
            }
            let mut bytes = Vec::new();
            entry
                .read_to_end(&mut bytes)
                .map_err(|e| format!("read {name}: {e}"))?;
            let key = format!(
                "minecraft:{}",
                name.strip_prefix("assets/minecraft/").unwrap_or(&name)
            );
            files.insert(key, bytes);
        }
        if files.is_empty() {
            return Err(format!(
                "{} contains no assets/minecraft/blockstates|models|textures",
                path.display()
            ));
        }
        Ok(Self {
            files,
            source: path.display().to_string(),
        })
    }

    fn from_dir(path: &Path) -> Result<Self, String> {
        let root = if path.join("assets/minecraft").is_dir() {
            path.join("assets/minecraft")
        } else if path.join("minecraft").is_dir() {
            path.join("minecraft")
        } else if path.join("blockstates").is_dir() {
            path.to_path_buf()
        } else {
            return Err(format!(
                "{} is not an assets dir (expected assets/minecraft/blockstates or blockstates)",
                path.display()
            ));
        };
        let mut files = HashMap::new();
        for sub in ["blockstates", "models", "textures"] {
            let dir = root.join(sub);
            if dir.is_dir() {
                walk_dir(&dir, &root, &mut files)?;
            }
        }
        if files.is_empty() {
            return Err(format!("no assets found under {}", root.display()));
        }
        Ok(Self {
            files,
            source: path.display().to_string(),
        })
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.files.keys()
    }

    pub fn get(&self, key: &str) -> Option<&[u8]> {
        self.files.get(key).map(|v| v.as_slice())
    }
}

impl ResourceProvider for AssetStore {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        self.files.get(&id.0).cloned()
    }
}

fn walk_dir(dir: &Path, root: &Path, files: &mut HashMap<String, Vec<u8>>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            walk_dir(&path, root, files)?;
        } else if path.extension().is_some_and(|e| e == "json" || e == "png") {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            let key = format!("minecraft:{rel}");
            let bytes =
                std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            files.insert(key, bytes);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sprite map (deterministic path -> layer)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Sprite {
    pub layer: u16,
    pub width: u16,
    pub height: u16,
    pub animated: bool,
    pub has_alpha: bool,
}

#[derive(Clone, Debug)]
pub struct SpriteInfo {
    pub path: String,
    pub layer: u16,
    pub width: u16,
    pub height: u16,
    pub animated: bool,
    pub has_alpha: bool,
}

#[derive(Default)]
struct SpriteMap {
    map: HashMap<String, Sprite>,
    next: u16,
    missing: usize,
}

impl SpriteMap {
    fn get(&self, path: &ResourcePath) -> Option<Sprite> {
        self.map.get(&path.0).copied()
    }

    fn ensure(&mut self, path: &ResourcePath, bytes: &[u8]) -> Option<Sprite> {
        if let Some(s) = self.get(path) {
            return Some(s);
        }
        let (w, h, has_alpha) = match image::load_from_memory(bytes) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let has_alpha = rgba.pixels().any(|p| p.0[3] < 255);
                (w as u16, h as u16, has_alpha)
            }
            Err(_) => {
                let (w, h) = png_dimensions(bytes).unwrap_or((16, 16));
                (w, h, false)
            }
        };
        if self.next == u16::MAX {
            self.missing += 1;
            return None;
        }
        // Vertical strips are animated texture atlases; use frame 0 for UVs.
        let animated = h > w && h % w == 0;
        let sprite = Sprite {
            layer: self.next,
            width: w,
            height: if animated { w } else { h },
            animated,
            has_alpha,
        };
        self.next += 1;
        self.map.insert(path.0.clone(), sprite);
        Some(sprite)
    }
}

fn png_dimensions(bytes: &[u8]) -> Option<(u16, u16)> {
    if bytes.len() < 24 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?) as u16;
    let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?) as u16;
    Some((w.max(1), h.max(1)))
}

// ---------------------------------------------------------------------------
// Model bake (trimmed from mc/block.rs)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub struct BlockMeshVertex {
    pub position: Vec3,
    pub tex_coords: [u16; 2],
}

#[derive(Clone, Debug)]
pub struct BlockModelFace {
    pub vertices: [BlockMeshVertex; 4],
    pub normal: Vec3,
    pub tint_index: i32,
    pub sprite_layer: u32,
    pub has_alpha: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ModelMesh {
    pub north: Vec<BlockModelFace>,
    pub south: Vec<BlockModelFace>,
    pub west: Vec<BlockModelFace>,
    pub east: Vec<BlockModelFace>,
    pub up: Vec<BlockModelFace>,
    pub down: Vec<BlockModelFace>,
    pub any: Vec<BlockModelFace>,
    pub cull: u8,
}

fn recurse_model_parents(
    model: &schemas::Model,
    provider: &dyn ResourceProvider,
    models: &mut Vec<ResourcePath>,
) {
    if let Some(parent_path_string) = &model.parent {
        let parent_path = ResourcePath::from(parent_path_string)
            .prepend("models/")
            .append(".json");
        if let Some(source) = provider.get_string(&parent_path) {
            if let Ok(parent) = serde_json::from_str::<schemas::Model>(&source) {
                recurse_model_parents(&parent, provider, models);
                models.push(parent_path);
            }
        }
    }
}

fn resolve_model(model: schemas::Model, provider: &dyn ResourceProvider) -> schemas::Model {
    if model.parent.is_none() {
        return model;
    }
    let mut parent_paths = Vec::new();
    recurse_model_parents(&model, provider, &mut parent_paths);
    let parents: Vec<schemas::Model> = parent_paths
        .iter()
        .filter_map(|p| serde_json::from_str::<schemas::Model>(&provider.get_string(p)?).ok())
        .collect();
    ModelResolver::resolve_model([&model].into_iter().chain(parents.iter()))
}

fn get_sprite_uv(
    face: &schemas::models::ElementFace,
    sprites: &mut SpriteMap,
    provider: &dyn ResourceProvider,
) -> Option<([(u16, u16); 2], Sprite)> {
    let texture_path = ResourcePath::from(&face.texture.0);
    let sprite = match sprites.get(&texture_path) {
        Some(s) => s,
        None => {
            let png = texture_path.prepend("textures/").append(".png");
            let bytes = provider.get_bytes(&png)?;
            sprites.ensure(&texture_path, &bytes)?
        }
    };
    let uv = face.uv.unwrap_or([0.0, 0.0, 16.0, 16.0]).map(|x| x as u16);
    let tw = (sprite.width, sprite.height);
    let uv = [
        (uv[0] as u32 * sprite.width as u32 / 16) as u16,
        (uv[1] as u32 * sprite.height as u32 / 16) as u16,
        (uv[2] as u32 * sprite.width as u32 / 16) as u16,
        (uv[3] as u32 * sprite.height as u32 / 16) as u16,
    ];
    let uvs = match face.rotation {
        0 => ((uv[0], uv[1]), (uv[2], uv[3])),
        90 => ((tw.1 - uv[1], uv[0]), (tw.1 - uv[3], uv[2])),
        180 => ((tw.0 - uv[0], tw.1 - uv[1]), (tw.0 - uv[2], tw.1 - uv[3])),
        270 => ((uv[1], tw.0 - uv[0]), (uv[3], tw.0 - uv[2])),
        _ => return None,
    };
    Some(([uvs.0, uvs.1], sprite))
}

fn bake_models<'a>(
    model_properties: impl IntoIterator<Item = &'a ModelProperties>,
    provider: &dyn ResourceProvider,
    sprites: &mut SpriteMap,
) -> ModelMesh {
    let mut result = ModelMesh::default();
    for model_properties in model_properties {
        let model_path = ResourcePath::from(&model_properties.model)
            .prepend("models/")
            .append(".json");
        let Some(source) = provider.get_string(&model_path) else {
            continue;
        };
        let Ok(model) = serde_json::from_str::<schemas::Model>(&source) else {
            continue;
        };
        let model = resolve_model(model, provider);
        if let Some(textures) = &model.textures {
            let unallocated: Vec<(ResourcePath, Vec<u8>)> = textures
                .iter()
                .filter_map(|(_, texture)| {
                    let path = ResourcePath::from(&texture.0);
                    if sprites.get(&path).is_some() {
                        return None;
                    }
                    provider
                        .get_bytes(&path.prepend("textures/").append(".png"))
                        .map(|b| (path, b))
                })
                .collect();
            for (path, bytes) in unallocated {
                sprites.ensure(&path, &bytes);
            }
        }
        let Some(elements) = model.elements.as_ref() else {
            continue;
        };
        for element in elements {
            let north = element.faces.get(&schemas::models::BlockFace::North);
            let east = element.faces.get(&schemas::models::BlockFace::East);
            let south = element.faces.get(&schemas::models::BlockFace::South);
            let west = element.faces.get(&schemas::models::BlockFace::West);
            let up = element.faces.get(&schemas::models::BlockFace::Up);
            let down = element.faces.get(&schemas::models::BlockFace::Down);

            let rot = &element.rotation;
            let matrix = match rot.axis {
                schemas::models::Axis::X => Mat3::from_rotation_x(rot.angle.to_radians()),
                schemas::models::Axis::Y => Mat3::from_rotation_y(rot.angle.to_radians()),
                schemas::models::Axis::Z => Mat3::from_rotation_z(rot.angle.to_radians()),
            };
            let origin = Vec3::from_array(rot.origin) / 16.0;
            let transform = |v: Vec3| {
                let v = match model_properties.x {
                    0 => v,
                    90 => vec3(v.x, 1.0 - v.z, v.y),
                    180 => vec3(v.x, 1.0 - v.y, 1.0 - v.z),
                    270 => vec3(v.x, v.z, 1.0 - v.y),
                    _ => v,
                };
                let v = matrix * (v - origin) + origin;
                match model_properties.y {
                    0 => v,
                    90 => vec3(1.0 - v.z, v.y, v.x),
                    180 => vec3(1.0 - v.x, v.y, 1.0 - v.z),
                    270 => vec3(v.z, v.y, 1.0 - v.x),
                    _ => v,
                }
            };

            let p000 = transform(vec3(element.from[0], element.from[1], element.from[2]) / 16.0);
            let p001 = transform(vec3(element.from[0], element.from[1], element.to[2]) / 16.0);
            let p010 = transform(vec3(element.from[0], element.to[1], element.from[2]) / 16.0);
            let p011 = transform(vec3(element.from[0], element.to[1], element.to[2]) / 16.0);
            let p100 = transform(vec3(element.to[0], element.from[1], element.from[2]) / 16.0);
            let p101 = transform(vec3(element.to[0], element.from[1], element.to[2]) / 16.0);
            let p110 = transform(vec3(element.to[0], element.to[1], element.from[2]) / 16.0);
            let p111 = transform(vec3(element.to[0], element.to[1], element.to[2]) / 16.0);

            let mut push = |face: &schemas::models::ElementFace,
                            verts: [Vec3; 4],
                            uv_idx: [(usize, usize); 4],
                            normal: Vec3| {
                let Some((uv, sprite)) = get_sprite_uv(face, sprites, provider) else {
                    return;
                };
                let vertices = [
                    BlockMeshVertex {
                        position: verts[0],
                        tex_coords: [uv[uv_idx[0].0].0, uv[uv_idx[0].1].1],
                    },
                    BlockMeshVertex {
                        position: verts[1],
                        tex_coords: [uv[uv_idx[1].0].0, uv[uv_idx[1].1].1],
                    },
                    BlockMeshVertex {
                        position: verts[2],
                        tex_coords: [uv[uv_idx[2].0].0, uv[uv_idx[2].1].1],
                    },
                    BlockMeshVertex {
                        position: verts[3],
                        tex_coords: [uv[uv_idx[3].0].0, uv[uv_idx[3].1].1],
                    },
                ];
                let face_data = BlockModelFace {
                    vertices,
                    normal,
                    tint_index: face.tint_index,
                    sprite_layer: sprite.layer as u32,
                    has_alpha: sprite.has_alpha,
                };
                let full_face = vertices.iter().all(|v| v.position.fract() == Vec3::ZERO) as u8;
                if verts[0].x == 0.0 && verts[1].x == 0.0 && verts[2].x == 0.0 {
                    result.west.push(face_data);
                    result.cull |= full_face << 0;
                } else if verts[0].x == 1.0 && verts[1].x == 1.0 && verts[2].x == 1.0 {
                    result.east.push(face_data);
                    result.cull |= full_face << 1;
                } else if verts[0].y == 0.0 && verts[1].y == 0.0 && verts[2].y == 0.0 {
                    result.down.push(face_data);
                    result.cull |= full_face << 2;
                } else if verts[0].y == 1.0 && verts[1].y == 1.0 && verts[2].y == 1.0 {
                    result.up.push(face_data);
                    result.cull |= full_face << 3;
                } else if verts[0].z == 0.0 && verts[1].z == 0.0 && verts[2].z == 0.0 {
                    result.north.push(face_data);
                    result.cull |= full_face << 4;
                } else if verts[0].z == 1.0 && verts[1].z == 1.0 && verts[2].z == 1.0 {
                    result.south.push(face_data);
                    result.cull |= full_face << 5;
                } else {
                    result.any.push(face_data);
                }
            };

            if let Some(f) = south {
                push(
                    f,
                    [p101, p111, p011, p001],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(0.0, 0.0, 1.0),
                );
            }
            if let Some(f) = west {
                push(
                    f,
                    [p001, p011, p010, p000],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(-1.0, 0.0, 0.0),
                );
            }
            if let Some(f) = north {
                push(
                    f,
                    [p000, p010, p110, p100],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(0.0, 0.0, -1.0),
                );
            }
            if let Some(f) = east {
                push(
                    f,
                    [p100, p110, p111, p101],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(1.0, 0.0, 0.0),
                );
            }
            if let Some(f) = up {
                push(
                    f,
                    [p010, p011, p111, p110],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(0.0, 1.0, 0.0),
                );
            }
            if let Some(f) = down {
                push(
                    f,
                    [p000, p100, p101, p001],
                    [(1, 1), (1, 0), (0, 0), (0, 1)],
                    vec3(0.0, -1.0, 0.0),
                );
            }
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Blockstate / block manager
// ---------------------------------------------------------------------------

struct RealBlockManager {
    blockstates: HashMap<String, schemas::BlockStates>,
    sprites: SpriteMap,
    pub blockstate_files: usize,
    pub variant_keys: usize,
    pub multipart_cases: usize,
    pub missing_textures: usize,
}

fn parse_state_value(value: &str) -> StateValue {
    match value {
        "true" => StateValue::Bool(true),
        "false" => StateValue::Bool(false),
        other => StateValue::String(other.to_string()),
    }
}

fn parse_variant_key(key: &str) -> Vec<(String, StateValue)> {
    key.split(',')
        .filter(|p| !p.is_empty())
        .filter_map(|kv| {
            let (k, v) = kv.split_once('=')?;
            Some((k.to_string(), parse_state_value(v)))
        })
        .collect()
}

fn props_from_state_key(key: &str) -> (String, Vec<(String, StateValue)>) {
    let mut parts = key.split('|');
    let name = parts.next().unwrap_or(key).to_string();
    let props = parts
        .filter_map(|p| {
            let (k, v) = p.split_once('=')?;
            Some((k.to_string(), parse_state_value(v)))
        })
        .collect();
    (name, props)
}

impl RealBlockManager {
    fn new(assets: &AssetStore) -> Self {
        let mut blockstates = HashMap::new();
        let mut variant_keys = 0;
        let mut multipart_cases = 0;
        let mut blockstate_files = 0;
        for key in assets.keys() {
            let Some(rel) = key.strip_prefix("minecraft:blockstates/") else {
                continue;
            };
            let Some(name) = rel.strip_suffix(".json") else {
                continue;
            };
            let Some(bytes) = assets.get(key) else {
                continue;
            };
            let Ok(bs) = serde_json::from_slice::<schemas::BlockStates>(bytes) else {
                continue;
            };
            blockstate_files += 1;
            match &bs {
                schemas::BlockStates::Variants { variants } => variant_keys += variants.len(),
                schemas::BlockStates::Multipart { cases } => multipart_cases += cases.len(),
            }
            blockstates.insert(format!("minecraft:{name}"), bs);
        }
        Self {
            blockstates,
            sprites: SpriteMap::default(),
            blockstate_files,
            variant_keys,
            multipart_cases,
            missing_textures: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Public table builder
// ---------------------------------------------------------------------------

pub struct RealModelStats {
    pub source: String,
    pub blockstate_files: usize,
    pub variant_keys: usize,
    pub multipart_cases: usize,
    pub states_total: usize,
    pub states_resolved: usize,
    pub states_missing: usize,
    pub models: usize,
    pub faces: usize,
    pub sprites: usize,
    pub sprite_info: Vec<SpriteInfo>,
    pub missing_textures: usize,
    pub clamped_vertices: usize,
    pub skipped_rotated: usize,
    pub table_bytes: usize,
    pub gpu_table_bytes: usize,
}

pub fn build_real_model_table(
    assets: &AssetStore,
    registry: &crate::world::StateRegistry,
) -> Result<(Box<ModelTable>, RealModelStats), String> {
    let mut manager = RealBlockManager::new(assets);
    let mut model_by_key: HashMap<String, i32> = HashMap::new();
    let mut clamped_vertices = 0usize;
    let mut resolved = 0usize;
    let mut missing = 0usize;
    let mut skipped_rotated = 0usize;

    let mut models: Vec<GpuModel> = Vec::new();
    let mut gpu_faces: Vec<GpuFace> = Vec::new();
    let mut mappings: Vec<StateMapping> = Vec::new();

    for (i, state) in registry.states.iter().enumerate() {
        let (name, props) = props_from_state_key(&state.key);
        let state_id = (i + 1) as u32;
        let cache_key = format!("{name}|{}", state.key);
        let model_index = if let Some(&idx) = model_by_key.get(&cache_key) {
            idx
        } else {
            let mesh = bake_state(&mut manager, assets, &name, &props);
            let Some(mesh) = mesh else {
                missing += 1;
                continue;
            };
            let idx = models.len() as i32;
            let face_start = gpu_faces.len() as u32;
            for dir in 0..6u32 {
                let faces = match dir {
                    0 => &mesh.west,
                    1 => &mesh.east,
                    2 => &mesh.down,
                    3 => &mesh.up,
                    4 => &mesh.north,
                    _ => &mesh.south,
                };
                for face in faces {
                    push_gpu_face(
                        &mut gpu_faces,
                        face,
                        dir,
                        NORMAL_CODES[dir as usize],
                        false,
                        &mut clamped_vertices,
                        &mut skipped_rotated,
                    );
                }
            }
            for face in &mesh.any {
                let code = normal_code(&face.normal);
                push_gpu_face(
                    &mut gpu_faces,
                    face,
                    ANY_FACE,
                    code,
                    true,
                    &mut clamped_vertices,
                    &mut skipped_rotated,
                );
            }
            let count = gpu_faces.len() as u32 - face_start;

            models.push(GpuModel {
                face_start,
                face_count: count,
                cull_mask: mesh.cull as u32,
                _pad: 0,
            });

            model_by_key.insert(cache_key.clone(), idx);
            idx
        };
        if model_index >= 0 {
            mappings.push(StateMapping {
                state: state_id,
                model: model_index,
            });
            resolved += 1;
        }
    }

    let model_count = models.len();
    let table = ModelTable::from_vecs(models, gpu_faces, mappings);
    let table_bytes = model_count * size_of::<GpuModel>()
        + table.faces.len() * size_of::<GpuFace>()
        + table.mapping_count as usize * size_of::<StateMapping>()
        + 16;
    let face_count = table.face_count as usize;
    let model_count_out = table.model_count as usize;
    let gpu_table_bytes = ModelTable::gpu_bytes_len();
    Ok((
        Box::new(table),
        RealModelStats {
            source: assets.source.clone(),
            blockstate_files: manager.blockstate_files,
            variant_keys: manager.variant_keys,
            multipart_cases: manager.multipart_cases,
            states_total: registry.states.len(),
            states_resolved: resolved,
            states_missing: missing,
            models: model_count_out,
            faces: face_count,
            sprites: manager.sprites.map.len(),
            sprite_info: {
                let mut info: Vec<SpriteInfo> = manager
                    .sprites
                    .map
                    .iter()
                    .map(|(path, s)| SpriteInfo {
                        path: path.clone(),
                        has_alpha: s.has_alpha,
                        layer: s.layer,
                        width: s.width,
                        height: s.height,
                        animated: s.animated,
                    })
                    .collect();
                info.sort_by_key(|s| s.layer);
                info
            },
            missing_textures: manager.sprites.missing,
            clamped_vertices,
            skipped_rotated,
            table_bytes,
            gpu_table_bytes,
        },
    ))
}

fn bake_state(
    manager: &mut RealBlockManager,
    assets: &AssetStore,
    name: &str,
    props: &[(String, StateValue)],
) -> Option<ModelMesh> {
    let bs = manager.blockstates.get(name).cloned()?;
    match &bs {
        schemas::BlockStates::Variants { variants } => {
            let mut keys: Vec<_> = variants.iter().collect();
            keys.sort_by(|a, b| a.0.cmp(b.0));
            let state_map: HashMap<&str, &StateValue> =
                props.iter().map(|(k, v)| (k.as_str(), v)).collect();
            // NBT state keys only carry non-default properties. Treat a
            // property absent from the state as "any", then take the first
            // sorted variant. This makes the property-less canonical state
            // (e.g. minecraft:grass_block) resolve to its snowy=false model.
            let found = keys.into_iter().find(|(variant_key, _)| {
                parse_variant_key(variant_key)
                    .iter()
                    .all(|(k, v)| state_map.get(k.as_str()).is_none_or(|sv| *sv == v))
            })?;
            let mp = found.1.models().first()?;
            manager.missing_textures += 0;
            Some(bake_models(
                std::slice::from_ref(mp),
                assets,
                &mut manager.sprites,
            ))
        }
        schemas::BlockStates::Multipart { cases } => {
            let state_map: HashMap<&str, &StateValue> =
                props.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let applying: Vec<&ModelProperties> = cases
                .iter()
                .filter(|case| case.applies(state_map.iter().map(|(k, v)| (*k, *v))))
                .flat_map(|case| case.apply.models().iter())
                .collect();
            if applying.is_empty() {
                return None;
            }
            Some(bake_models(applying, assets, &mut manager.sprites))
        }
    }
}

fn normal_code(n: &Vec3) -> u32 {
    if *n == Vec3::new(-1.0, 0.0, 0.0) {
        1
    } else if *n == Vec3::new(1.0, 0.0, 0.0) {
        2
    } else if *n == Vec3::new(0.0, 1.0, 0.0) {
        3
    } else if *n == Vec3::new(0.0, -1.0, 0.0) {
        4
    } else if *n == Vec3::new(0.0, 0.0, 1.0) {
        5
    } else if *n == Vec3::new(0.0, 0.0, -1.0) {
        6
    } else {
        3
    }
}

#[allow(clippy::too_many_arguments)]
fn push_gpu_face(
    faces: &mut Vec<GpuFace>,
    face: &BlockModelFace,
    cull_face: u32,
    normal: u32,
    skip_ao: bool,
    clamped: &mut usize,
    skipped_rotated: &mut usize,
) {
    let mut positions = [0i32; 12];
    let mut uv = [0u32; 8];
    for (v, vert) in face.vertices.iter().enumerate() {
        for a in 0..3 {
            let raw = (vert.position[a] * 16.0).round() as i32;
            let c = raw.clamp(0, 16);
            if c != raw {
                *clamped += 1;
            }
            positions[v * 3 + a] = c;
        }
        uv[v * 2] = vert.tex_coords[0] as u32;
        uv[v * 2 + 1] = vert.tex_coords[1] as u32;
    }
    let skip_ao = skip_ao || face.has_alpha;
    let Some(packed) = GpuFace::pack(
        positions,
        uv,
        normal,
        face.tint_index,
        face.sprite_layer,
        cull_face,
        [0; 4],
        [3; 4],
        skip_ao,
    ) else {
        *skipped_rotated += 1;
        return;
    };
    faces.push(packed);
}
