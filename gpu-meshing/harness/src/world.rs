//! Real-world loading for the stress harness.
//!
//! Uses `fastanvil::Region` for region/compression handling and fastanvil's
//! `BlockData<T>` for the packed 1.18+ block-state arrays. The chunk NBT is
//! deserialized into a small local struct because the demo world is
//! DataVersion 5023 and fastanvil 0.32's `CurrentJavaChunk` only understands
//! the older `{Name, Properties}` palette entries (this world uses strings and
//! `{id, properties}` / `{"": name}` compounds; see the README).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use fastanvil::{BlockData, Region};
use fastnbt::Value;
use serde::Deserialize;

use shared_mesh::{
    BLOCK_COUNT, GpuModel, MAX_STATE_MAPPINGS, ModelTable, NO_TINT, SectionInput, StateMapping,
    block_index, full_cube_face,
};

#[derive(Deserialize, Debug)]
pub struct ModernSection {
    #[serde(rename = "Y")]
    pub y: i8,
    #[serde(default)]
    pub block_states: BlockData<Value>,
}

#[derive(Deserialize, Debug)]
pub struct ModernChunk {
    #[serde(rename = "DataVersion")]
    pub data_version: i32,
    #[serde(rename = "Status")]
    pub status: String,
    #[serde(rename = "xPos")]
    pub x_pos: i32,
    #[serde(rename = "zPos")]
    pub z_pos: i32,
    #[serde(default)]
    pub sections: Vec<ModernSection>,
}

#[derive(Clone, Debug)]
pub struct StateInfo {
    pub key: String,
    pub name: String,
    pub sprite_layer: u32,
    pub tint_index: i32,
}

/// Deterministic state registry. All air/liquid/small-plant states map to id
/// 0 (no model); every solid state gets a unique id.
#[derive(Default, Clone)]
pub struct StateRegistry {
    pub states: Vec<StateInfo>,
    by_key: HashMap<String, u32>,
    /// Real-model mode keeps liquids/plants/cutouts as distinct states; the
    /// synthetic stress mapping collapses them to air.
    pub keep_non_air: bool,
}

impl StateRegistry {
    pub fn real() -> Self {
        Self {
            keep_non_air: true,
            ..Default::default()
        }
    }

    pub fn intern(&mut self, key: &str, name: &str) -> u32 {
        if self.keep_non_air {
            if is_air_only(name) {
                return 0;
            }
        } else if is_empty_like(name) {
            return 0;
        }
        if let Some(&id) = self.by_key.get(key) {
            return id;
        }
        let id = self.states.len() as u32 + 1;
        let sprite_layer = (stable_hash(key) % 8) as u32;
        let tint_index = if name.contains("leaves")
            || name.contains("vine")
            || name.ends_with("_grass")
            || name == "minecraft:short_grass"
            || name == "minecraft:grass_block"
        {
            1
        } else {
            NO_TINT
        };
        self.states.push(StateInfo {
            key: key.to_string(),
            name: name.to_string(),
            sprite_layer,
            tint_index,
        });
        self.by_key.insert(key.to_string(), id);
        id
    }

    pub fn solid_count(&self) -> usize {
        self.states.len()
    }
}

pub fn stable_hash(s: &str) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Blocks treated as empty by the stress mapping. Everything else is a full
/// cube, including leaves/logs etc. The mapping is documented in the README.
pub fn is_air_only(name: &str) -> bool {
    matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}

pub fn is_empty_like(name: &str) -> bool {
    let n = name.strip_prefix("minecraft:").unwrap_or(name);
    matches!(
        n,
        "air"
            | "cave_air"
            | "void_air"
            | "water"
            | "lava"
            | "bubble_column"
            | "kelp"
            | "kelp_plant"
            | "seagrass"
            | "tall_seagrass"
            | "short_grass"
            | "grass"
            | "fern"
            | "large_fern"
            | "dead_bush"
            | "dandelion"
            | "poppy"
            | "blue_orchid"
            | "allium"
            | "azure_bluet"
            | "red_tulip"
            | "orange_tulip"
            | "white_tulip"
            | "pink_tulip"
            | "oxeye_daisy"
            | "cornflower"
            | "lily_of_the_valley"
            | "torchflower"
            | "wither_rose"
            | "sunflower"
            | "lilac"
            | "rose_bush"
            | "peony"
            | "wheat"
            | "carrots"
            | "potatoes"
            | "beetroots"
            | "torch"
            | "wall_torch"
            | "soul_torch"
            | "soul_wall_torch"
            | "redstone_wire"
            | "tripwire"
            | "rail"
            | "powered_rail"
            | "detector_rail"
            | "activator_rail"
            | "lever"
            | "vine"
    ) || n.ends_with("_sapling")
        || n.ends_with("_mushroom")
        || n.ends_with("_flower")
        || n.ends_with("_coral")
        || n.ends_with("_carpet")
}

fn value_name(v: &Value) -> Option<&str> {
    match v {
        Value::String(s) => Some(s),
        Value::Compound(m) => {
            if let Some(Value::String(s)) = m.get("id") {
                Some(s)
            } else if let Some(Value::String(s)) = m.get("Name") {
                Some(s)
            } else if let Some(Value::String(s)) = m.get("") {
                Some(s)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn value_key(v: &Value) -> Option<String> {
    let name = value_name(v)?;
    let props = match v {
        Value::Compound(m) => m
            .get("properties")
            .or_else(|| m.get("Properties"))
            .and_then(|p| match p {
                Value::Compound(c) => Some(c),
                _ => None,
            }),
        _ => None,
    };
    let Some(props) = props else {
        return Some(name.to_string());
    };
    let mut entries: Vec<(&String, &Value)> = props.iter().collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut key = String::from(name);
    for (k, v) in entries {
        let vs = v.as_str().unwrap_or("?");
        key.push('|');
        key.push_str(k);
        key.push('=');
        key.push_str(vs);
    }
    Some(key)
}

#[derive(Clone, Debug)]
pub struct SectionSource {
    pub chunk_x: i32,
    pub chunk_z: i32,
    pub section_y: i8,
    /// Global state ids per palette slot. 0 = air/empty.
    pub palette: Vec<u32>,
    /// Palette-local indices in section-feed order (y<<8 | z<<4 | x).
    pub indices: Vec<u16>,
    pub solid_blocks: u32,
}

impl SectionSource {
    pub fn origin(&self) -> (i32, i32, i8) {
        (self.chunk_x, self.chunk_z, self.section_y)
    }

    pub fn to_input(&self) -> SectionInput {
        let mut input = SectionInput::empty();
        input.palette_len = self.palette.len() as u32;
        let n = self.palette.len().min(shared_mesh::MAX_PALETTE);
        input.palette[..n].copy_from_slice(&self.palette[..n]);
        input.tint_color = 0x0059_bd91;
        let mut i = 0;
        while i < BLOCK_COUNT {
            let local = self.indices[i] as u32;
            input.indices[i] = local;
            // The world has no light region files. Synthetic sky light: 15 for
            // empty cells, 0 for solid cells.
            let state = if local < input.palette_len {
                input.palette[local as usize]
            } else {
                0
            };
            input.light[i] = if state == 0 { 0xf0 } else { 0x00 };
            i += 1;
        }
        input
    }
}

#[derive(Default, Clone)]
pub struct SectionSelection {
    pub sections: Vec<SectionSource>,
    pub total_candidates: usize,
}

pub struct LoadOptions {
    pub region_dir: PathBuf,
    pub region_filter: Option<Vec<String>>,
    pub max_regions: Option<usize>,
    pub target_sections: usize,
    /// Keep only sections whose chunk is within `chunk_radius` of this center.
    pub center_chunk: Option<(i32, i32)>,
    pub chunk_radius: i32,
    /// Keep all non-air states (real models) instead of collapsing liquids/plants.
    pub keep_non_air: bool,
}

pub struct LoadedWorld {
    pub region_dir: PathBuf,
    pub data_versions: Vec<i32>,
    pub region_files: Vec<String>,
    pub chunks: usize,
    pub sections_seen: usize,
    pub solid_candidates: usize,
    pub parse_errors: usize,
    pub parse_error_samples: Vec<String>,
    pub statuses: HashMap<String, usize>,
    pub registry: StateRegistry,
    pub sections: Vec<SectionSource>,
    pub fastanvil_note: String,
}

pub fn discover_region_dirs(world: &Path) -> Vec<(PathBuf, u64, usize)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, u64, usize)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if path.file_name().is_some_and(|n| n == "region") {
                let mut bytes = 0u64;
                let mut files = 0usize;
                if let Ok(rd) = std::fs::read_dir(&path) {
                    for f in rd.filter_map(Result::ok) {
                        if f.path().extension().is_some_and(|e| e == "mca") {
                            bytes += f.metadata().map(|m| m.len()).unwrap_or(0);
                            files += 1;
                        }
                    }
                }
                if files > 0 {
                    out.push((path, bytes, files));
                }
            } else {
                walk(&path, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(world, &mut out);
    out.sort_by_key(|(_, bytes, _)| std::cmp::Reverse(*bytes));
    out
}

pub fn load_world(opts: &LoadOptions) -> Result<LoadedWorld, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(&opts.region_dir)
        .map_err(|e| format!("read {}: {e}", opts.region_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "mca"))
        .collect();
    files.sort();
    if let Some(filter) = &opts.region_filter {
        files.retain(|p| {
            p.file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .is_some_and(|s| filter.iter().any(|f| f == &s))
        });
    }
    if let Some(max) = opts.max_regions {
        files.truncate(max);
    }
    if files.is_empty() {
        return Err(format!(
            "no .mca region files selected in {}",
            opts.region_dir.display()
        ));
    }

    let mut registry = StateRegistry {
        keep_non_air: opts.keep_non_air,
        ..Default::default()
    };
    let mut sections = Vec::new();
    let mut data_versions = Vec::new();
    let mut statuses: HashMap<String, usize> = HashMap::new();
    let mut chunks = 0usize;
    let mut sections_seen = 0usize;
    let mut solid_candidates = 0usize;
    let mut parse_errors = 0usize;
    let mut parse_error_samples = Vec::new();
    let mut fastanvil_note = String::new();
    let mut region_files = Vec::new();
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;

    for path in &files {
        let stem = path.file_stem().unwrap().to_string_lossy().to_string();
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut region = Region::from_stream(file)
            .map_err(|e| format!("parse region {}: {e}", path.display()))?;
        region_files.push(stem.clone());
        for cx in 0..32 {
            for cz in 0..32 {
                let raw = match region.read_chunk(cx, cz) {
                    Ok(Some(raw)) => raw,
                    Ok(None) => continue,
                    Err(e) => {
                        parse_errors += 1;
                        if parse_error_samples.len() < 10 {
                            parse_error_samples
                                .push(format!("{stem} chunk {cx},{cz}: region read error: {e}"));
                        }
                        continue;
                    }
                };
                if fastanvil_note.is_empty() {
                    match fastnbt::from_bytes::<fastanvil::CurrentJavaChunk>(&raw) {
                        Ok(c) => {
                            fastanvil_note = format!(
                                "fastanvil::CurrentJavaChunk parsed (DataVersion {})",
                                c.data_version
                            );
                        }
                        Err(e) => {
                            fastanvil_note = format!(
                                "fastanvil::CurrentJavaChunk FAILED: {e}; using local modern-palette decoder"
                            );
                        }
                    }
                }
                let chunk: ModernChunk = match fastnbt::from_bytes(&raw) {
                    Ok(c) => c,
                    Err(e) => {
                        parse_errors += 1;
                        if parse_error_samples.len() < 10 {
                            parse_error_samples.push(format!("{stem} chunk {cx},{cz}: {e}"));
                        }
                        continue;
                    }
                };
                chunks += 1;
                if !data_versions.contains(&chunk.data_version) {
                    data_versions.push(chunk.data_version);
                }
                *statuses.entry(chunk.status.clone()).or_insert(0) += 1;

                for sec in &chunk.sections {
                    let pal = sec.block_states.palette();
                    if pal.is_empty() {
                        continue;
                    }
                    sections_seen += 1;
                    if pal.len() > shared_mesh::MAX_PALETTE {
                        parse_errors += 1;
                        if parse_error_samples.len() < 10 {
                            parse_error_samples.push(format!(
                                "{stem} chunk {cx},{cz} Y={}: palette len {} > {}",
                                sec.y,
                                pal.len(),
                                shared_mesh::MAX_PALETTE
                            ));
                        }
                        continue;
                    }

                    let mut state_ids = Vec::with_capacity(pal.len());
                    let mut ok = true;
                    for v in pal {
                        let Some(name) = value_name(v) else {
                            ok = false;
                            break;
                        };
                        let Some(key) = value_key(v) else {
                            ok = false;
                            break;
                        };
                        state_ids.push(registry.intern(&key, name));
                    }
                    if !ok {
                        parse_errors += 1;
                        if parse_error_samples.len() < 10 {
                            parse_error_samples.push(format!(
                                "{stem} chunk {cx},{cz} Y={}: bad palette entry",
                                sec.y
                            ));
                        }
                        continue;
                    }

                    let mut indices = vec![0u16; BLOCK_COUNT];
                    if let Some(iter) = sec.block_states.try_iter_indices() {
                        for (i, local) in iter.enumerate() {
                            if i >= BLOCK_COUNT || local as usize >= pal.len() {
                                ok = false;
                                break;
                            }
                            indices[i] = local as u16;
                        }
                    } else if pal.len() != 1 {
                        ok = false;
                    }
                    if !ok {
                        parse_errors += 1;
                        if parse_error_samples.len() < 10 {
                            parse_error_samples.push(format!(
                                "{stem} chunk {cx},{cz} Y={}: bad block-state data",
                                sec.y
                            ));
                        }
                        continue;
                    }

                    let mut solid_blocks = 0u32;
                    for &local in &indices {
                        if state_ids[local as usize] != 0 {
                            solid_blocks += 1;
                        }
                    }
                    if solid_blocks == 0 {
                        continue;
                    }
                    if let Some((cx, cz)) = opts.center_chunk {
                        if (chunk.x_pos - cx).abs() > opts.chunk_radius
                            || (chunk.z_pos - cz).abs() > opts.chunk_radius
                        {
                            continue;
                        }
                    }
                    solid_candidates += 1;
                    let source = SectionSource {
                        chunk_x: chunk.x_pos,
                        chunk_z: chunk.z_pos,
                        section_y: sec.y,
                        palette: state_ids,
                        indices,
                        solid_blocks,
                    };
                    if sections.len() < opts.target_sections {
                        sections.push(source);
                    } else if opts.target_sections > 0 {
                        // Deterministic reservoir sample across all selected
                        // region files, so a 20k request covers all 32 regions
                        // instead of stopping at the first few files.
                        rng_state ^= rng_state << 13;
                        rng_state ^= rng_state >> 7;
                        rng_state ^= rng_state << 17;
                        let slot = (rng_state % solid_candidates as u64) as usize;
                        if slot < opts.target_sections {
                            sections[slot] = source;
                        }
                    }
                }
            }
        }
    }

    if sections.is_empty() {
        return Err(format!(
            "no sections with solid blocks decoded from {} region files",
            region_files.len()
        ));
    }

    Ok(LoadedWorld {
        region_dir: opts.region_dir.clone(),
        data_versions,
        region_files,
        chunks,
        sections_seen,
        solid_candidates,
        parse_errors,
        parse_error_samples,
        statuses,
        registry,
        sections,
        fastanvil_note,
    })
}

/// Builds a fixed table of 64 full-cube model variants and maps every distinct
/// solid block state to one deterministically (FNV-1a of the full state key).
///
/// Variants 0..8 are tinted, 8..64 are untinted. Every model has six cullable
/// faces. Air/liquids/small plants were mapped to state 0 and get no mapping.
pub fn build_model_table(registry: &StateRegistry) -> Result<ModelTable, String> {
    const SYNTHETIC_VARIANTS: usize = 64;
    const TINTED_VARIANTS: usize = 8;
    if registry.states.len() > MAX_STATE_MAPPINGS {
        return Err(format!(
            "{} states exceed MAX_STATE_MAPPINGS={MAX_STATE_MAPPINGS}",
            registry.states.len()
        ));
    }

    let mut models = Vec::new();
    let mut faces = Vec::new();
    for variant in 0..SYNTHETIC_VARIANTS {
        let face_start = faces.len() as u32;
        let tinted = variant < TINTED_VARIANTS;
        for dir in 0..6u32 {
            let mut face = full_cube_face(dir, (variant % 8) as u32, NO_TINT);
            if tinted {
                face = face.with_tint_index(1);
            }
            faces.push(face);
        }
        models.push(GpuModel {
            face_start,
            face_count: 6,
            cull_mask: 0b11_1111,
            _pad: 0,
        });
    }

    let mut mappings = Vec::with_capacity(registry.states.len());
    for state in &registry.states {
        let h = stable_hash(&state.key) as usize;
        let model = if state.tint_index != NO_TINT {
            h % TINTED_VARIANTS
        } else {
            TINTED_VARIANTS + h % (SYNTHETIC_VARIANTS - TINTED_VARIANTS)
        };
        mappings.push(StateMapping {
            state: 0, // filled below
            model: model as i32,
        });
    }
    for (i, mapping) in mappings.iter_mut().enumerate() {
        mapping.state = (i + 1) as u32;
    }
    Ok(ModelTable::from_vecs(models, faces, mappings))
}

/// Deterministic Fisher-Yates shuffle so correctness/throughput selections are
/// reproducible and spread across regions.
pub fn shuffled_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let mut state = seed | 1;
    for i in (1..n).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

pub fn total_solid_blocks(sections: &[SectionSource]) -> u64 {
    sections.iter().map(|s| s.solid_blocks as u64).sum()
}

pub fn section_light_nonzero(input: &SectionInput) -> usize {
    input.light.iter().filter(|&&l| l != 0).count()
}

pub fn region_dir_from_arg(p: &str) -> PathBuf {
    PathBuf::from(p)
}

pub fn world_region_choice(world: &Path) -> Option<(PathBuf, u64, usize)> {
    discover_region_dirs(world).into_iter().next()
}

pub fn section_index_debug(s: &SectionSource) -> String {
    format!(
        "chunk({}, {}) Y={} solid={}",
        s.chunk_x, s.chunk_z, s.section_y, s.solid_blocks
    )
}

pub fn block_index_debug(x: i32, y: i32, z: i32) -> usize {
    block_index(x, y, z)
}
