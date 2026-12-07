//! Minimal read-only Anvil/NBT world loader for the terrain playground.
//!
//! Supports both the pre-1.18 chunk layout (`Level.Sections[]` with
//! `Palette`/`BlockStates`) and the modern layout (`sections[].block_states`),
//! which lets the demo read the bundled 1.16.5 `demo_world` while still being
//! useful with a newer save.
//!
//! Sections are stored as 4096 world-palette indices in YZX order, plus the
//! packed nibble `SkyLight` / `BlockLight` arrays. Biomes are reduced to a
//! small [`BiomeTint`] category so the mesher can return vanilla-ish grass /
//! foliage / water tints without a full biome registry.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use fastanvil::Region;
use fastnbt::Value;
use glam::{IVec2, IVec3, Vec3};

use wgpu_mc::mc::chunk::{FLUID_LAVA, FLUID_NONE, FLUID_WATER};

/// One of the three vanilla dimensions the demo can switch between.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dimension {
    Overworld,
    Nether,
    End,
}

impl Dimension {
    pub const ALL: [Dimension; 3] = [Dimension::Overworld, Dimension::Nether, Dimension::End];

    pub fn index(self) -> usize {
        match self {
            Dimension::Overworld => 0,
            Dimension::Nether => 1,
            Dimension::End => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dimension::Overworld => "Overworld",
            Dimension::Nether => "Nether",
            Dimension::End => "End",
        }
    }

    /// Candidate region directories, legacy layout first (the bundled POC
    /// world), then the modern `dimensions/<id>/region` layout.
    pub fn region_dirs(self, save: &Path) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        match self {
            Dimension::Overworld => {
                dirs.push(save.join("region"));
                dirs.push(save.join("dimensions/minecraft/overworld/region"));
            }
            Dimension::Nether => {
                dirs.push(save.join("DIM-1/region"));
                dirs.push(save.join("dimensions/minecraft/the_nether/region"));
            }
            Dimension::End => {
                dirs.push(save.join("DIM1/region"));
                dirs.push(save.join("dimensions/minecraft/the_end/region"));
            }
        }
        dirs
    }

    /// Sensible flycam start when the save has no player data for the
    /// dimension. Overworld normally comes from playerdata instead.
    pub fn fallback_spawn(self) -> Spawn {
        match self {
            Dimension::Overworld => Spawn {
                pos: Vec3::new(0.0, 80.0, 0.0),
                yaw: 0.0,
                pitch: 0.0,
            },
            // Vanilla's nether spawn is around x=z=0 on the roof of the
            // nether wastes; this is a safe point above the lava sea.
            Dimension::Nether => Spawn {
                pos: Vec3::new(8.0, 70.0, 8.0),
                yaw: 0.0,
                pitch: 0.0,
            },
            // The end's main island: stand east of the exit portal and look
            // back at the island/obsidian pillars.
            Dimension::End => Spawn {
                pos: Vec3::new(100.0, 70.0, 0.0),
                yaw: 90.0,
                pitch: 0.0,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

pub struct Section {
    /// World-palette index per block, YZX order.
    pub blocks: Vec<u16>,
    /// Nibble light levels (0..15), one per block, YZX order.
    pub sky_light: Vec<u8>,
    pub block_light: Vec<u8>,
}

pub struct Chunk {
    pub sections: HashMap<i32, Section>,
    /// 1.16-and-earlier per-chunk biome grid (4x4x4 cells, YZX order), or
    /// `None` when the modern per-section palette is used.
    pub legacy_biomes: Vec<BiomeTint>,
    /// 1.18+ per-section biome palettes.
    pub section_biomes: HashMap<i32, Vec<BiomeTint>>,
}

pub struct World {
    pub chunks: HashMap<IVec2, Chunk>,
    /// Index 0 is always air.
    pub palette: Vec<String>,
    name_to_index: HashMap<String, u16>,
}

impl World {
    fn new() -> Self {
        let mut world = Self {
            chunks: HashMap::new(),
            palette: Vec::new(),
            name_to_index: HashMap::new(),
        };
        world.palette_index("minecraft:air");
        world
    }

    fn palette_index(&mut self, name: &str) -> u16 {
        if let Some(index) = self.name_to_index.get(name) {
            return *index;
        }
        let index = self.palette.len() as u16;
        self.palette.push(name.to_string());
        self.name_to_index.insert(name.to_string(), index);
        index
    }

    /// World-palette index at a world block position, or `None` outside the
    /// loaded chunks.
    pub fn block_index_at(&self, pos: IVec3) -> Option<u16> {
        let chunk = self
            .chunks
            .get(&IVec2::new(pos.x.div_euclid(16), pos.z.div_euclid(16)))?;
        let section = chunk.sections.get(&pos.y.div_euclid(16))?;
        section
            .blocks
            .get(section_index(pos.x, pos.y, pos.z))
            .copied()
    }

    pub fn block_name_at(&self, pos: IVec3) -> Option<&str> {
        let index = self.block_index_at(pos)?;
        self.palette.get(index as usize).map(String::as_str)
    }

    /// Packed sky/block light at a world position. Sections above/outside the
    /// loaded region are treated as full sky, matching the engine's mesher
    /// halo default, so chunk borders do not go black.
    pub fn light_at(&self, pos: IVec3) -> Option<(u8, u8)> {
        let chunk = self
            .chunks
            .get(&IVec2::new(pos.x.div_euclid(16), pos.z.div_euclid(16)))?;
        let section = chunk.sections.get(&pos.y.div_euclid(16))?;
        let index = section_index(pos.x, pos.y, pos.z);
        Some((
            *section.sky_light.get(index).unwrap_or(&15),
            *section.block_light.get(index).unwrap_or(&0),
        ))
    }

    /// Vanilla-ish biome tint category for a block position. Falls back to
    /// plains when the chunk has no biome data.
    pub fn biome_tint(&self, pos: IVec3) -> BiomeTint {
        let Ok(_) = u8::try_from(pos.y) else {
            return BiomeTint::Plains;
        };
        let Some(chunk) = self
            .chunks
            .get(&IVec2::new(pos.x.div_euclid(16), pos.z.div_euclid(16)))
        else {
            return BiomeTint::Plains;
        };
        let section_y = pos.y.div_euclid(16);
        if let Some(biomes) = chunk.section_biomes.get(&section_y) {
            let index = (((pos.y & 15) >> 2) << 4 | ((pos.z & 15) >> 2) << 2 | ((pos.x & 15) >> 2))
                as usize;
            return biomes.get(index).copied().unwrap_or(BiomeTint::Plains);
        }
        if !chunk.legacy_biomes.is_empty() {
            let y = (pos.y.clamp(0, 255) >> 2) as usize;
            let index =
                (y << 4) | (((pos.z & 15) >> 2) << 2) as usize | ((pos.x & 15) >> 2) as usize;
            return chunk
                .legacy_biomes
                .get(index)
                .copied()
                .unwrap_or(BiomeTint::Plains);
        }
        BiomeTint::Plains
    }

    pub fn fluid_at(&self, pos: IVec3) -> u8 {
        match self.block_name_at(pos).unwrap_or("minecraft:air") {
            "minecraft:water" | "minecraft:flowing_water" | "minecraft:bubble_column" => {
                FLUID_WATER
            }
            "minecraft:lava" | "minecraft:flowing_lava" => FLUID_LAVA,
            _ => FLUID_NONE,
        }
    }

    pub fn section(&self, pos: IVec3) -> Option<&Section> {
        self.chunks
            .get(&IVec2::new(pos.x, pos.z))
            .and_then(|chunk| chunk.sections.get(&pos.y))
    }

    /// Lowest and highest section Y that actually contains blocks.
    fn section_y_range(&self) -> Option<(i32, i32)> {
        let mut range: Option<(i32, i32)> = None;
        for chunk in self.chunks.values() {
            for y in chunk.sections.keys() {
                range = Some(match range {
                    Some((lo, hi)) => (lo.min(*y), hi.max(*y)),
                    None => (*y, *y),
                });
            }
        }
        range
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiomeTint {
    Plains,
    Forest,
    Birch,
    Taiga,
    Swamp,
    Jungle,
    Savanna,
    Desert,
    Badlands,
    Snowy,
    Ocean,
    Nether,
    End,
    Other,
}

impl BiomeTint {
    pub fn from_legacy_id(id: i32) -> Self {
        // Vanilla 1.16 biome registry ids. The exact id set is stable for the
        // vanilla registry the bundled save was generated with; unknown ids
        // fall back to plains.
        match id {
            0 | 7 | 10 | 11 | 24 | 44..=50 => BiomeTint::Ocean,
            1 => BiomeTint::Plains,
            2 | 16 | 17 => BiomeTint::Desert,
            4 | 18 | 29 | 34 => BiomeTint::Forest,
            27 | 28 => BiomeTint::Birch,
            5 | 19 | 32 | 33 => BiomeTint::Taiga,
            6 => BiomeTint::Swamp,
            21..=23 => BiomeTint::Jungle,
            35 | 36 => BiomeTint::Savanna,
            37..=39 => BiomeTint::Badlands,
            12 | 13 | 26 | 30 | 31 => BiomeTint::Snowy,
            8 => BiomeTint::Nether,
            9 | 40..=43 => BiomeTint::End,
            3 | 14 | 15 | 20 | 25 => BiomeTint::Other,
            _ => BiomeTint::Plains,
        }
    }

    pub fn from_name(name: &str) -> Self {
        let name = name.strip_prefix("minecraft:").unwrap_or(name);
        if name.contains("swamp") {
            BiomeTint::Swamp
        } else if name.contains("jungle") {
            BiomeTint::Jungle
        } else if name.contains("birch") {
            BiomeTint::Birch
        } else if name.contains("taiga") || name.contains("grove") {
            BiomeTint::Taiga
        } else if name.contains("forest") || name.contains("wood") {
            BiomeTint::Forest
        } else if name.contains("savanna") {
            BiomeTint::Savanna
        } else if name.contains("desert") || name.contains("beach") {
            BiomeTint::Desert
        } else if name.contains("badlands") || name.contains("mesa") {
            BiomeTint::Badlands
        } else if name.contains("snow")
            || name.contains("frozen")
            || name.contains("ice")
            || name.contains("cold")
        {
            BiomeTint::Snowy
        } else if name.contains("ocean") || name.contains("river") {
            BiomeTint::Ocean
        } else if name.contains("nether") || name.contains("crimson") || name.contains("warped") {
            BiomeTint::Nether
        } else if name.contains("end") {
            BiomeTint::End
        } else if name.contains("plains") || name.contains("meadow") {
            BiomeTint::Plains
        } else {
            BiomeTint::Other
        }
    }

    pub fn grass_color(self) -> u32 {
        match self {
            BiomeTint::Plains => 0x91bd59,
            BiomeTint::Forest => 0x79c05a,
            BiomeTint::Birch => 0x88bb67,
            BiomeTint::Taiga => 0x86b783,
            BiomeTint::Swamp => 0x6a7039,
            BiomeTint::Jungle => 0x59c93c,
            BiomeTint::Savanna => 0xbfb755,
            BiomeTint::Desert => 0xbfb755,
            BiomeTint::Badlands => 0x90814d,
            BiomeTint::Snowy => 0x80b497,
            BiomeTint::Ocean => 0x8eb971,
            BiomeTint::Nether => 0xbfb755,
            BiomeTint::End => 0x8eb971,
            BiomeTint::Other => 0x91bd59,
        }
    }

    pub fn foliage_color(self) -> u32 {
        match self {
            BiomeTint::Plains => 0x77ab2f,
            BiomeTint::Forest => 0x59ae30,
            BiomeTint::Birch => 0x6ba941,
            BiomeTint::Taiga => 0x68a464,
            BiomeTint::Swamp => 0x6a7039,
            BiomeTint::Jungle => 0x30bb0b,
            BiomeTint::Savanna => 0xaea42a,
            BiomeTint::Desert => 0xaea42a,
            BiomeTint::Badlands => 0x9e814d,
            BiomeTint::Snowy => 0x60a17b,
            BiomeTint::Ocean => 0x71a74d,
            BiomeTint::Nether => 0xaea42a,
            BiomeTint::End => 0x71a74d,
            BiomeTint::Other => 0x77ab2f,
        }
    }

    pub fn water_color(self) -> u32 {
        match self {
            BiomeTint::Swamp => 0x617b64,
            BiomeTint::Snowy => 0x3938c9,
            BiomeTint::Ocean => 0x3f76e4,
            _ => 0x3f76e4,
        }
    }
}

fn section_index(x: i32, y: i32, z: i32) -> usize {
    ((y.rem_euclid(16) << 8) | (z.rem_euclid(16) << 4) | x.rem_euclid(16)) as usize
}

fn byte(value: Option<&Value>) -> Option<i32> {
    match value {
        Some(Value::Byte(v)) => Some(*v as i32),
        _ => None,
    }
}

/// Palette entries are either a bare string (modern full names) or a compound
/// whose name lives under `Name` (1.13-1.16), `id` (newer snapshots) or an
/// empty key.
fn palette_name(value: &Value) -> Option<&str> {
    match value {
        Value::String(name) => Some(name),
        Value::Compound(map) => map
            .get("Name")
            .or_else(|| map.get("id"))
            .or_else(|| map.get(""))
            .and_then(|name| match name {
                Value::String(name) => Some(name.as_str()),
                _ => None,
            }),
        _ => None,
    }
}

fn bits_for_palette(len: usize) -> usize {
    if len <= 1 {
        0
    } else {
        ((usize::BITS - (len - 1).leading_zeros()) as usize).max(4)
    }
}

/// Unpack a palette-indexed long array. Handles both the tightly packed
/// pre-1.16 layout (entries may straddle longs) and the 1.16+ padded layout
/// (each long holds `64 / bits` entries).
fn unpack_indices(data: &[i64], bits: usize, count: usize) -> Option<Vec<u16>> {
    if bits == 0 {
        return Some(vec![0; count]);
    }
    if bits > 16 {
        return None;
    }
    let per_long = 64 / bits;
    let padded_longs = count.div_ceil(per_long);
    let tight_longs = (count * bits).div_ceil(64);
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(count);

    if data.len() == padded_longs && padded_longs != tight_longs {
        for i in 0..count {
            let long = *data.get(i / per_long)? as u64;
            let shift = (i % per_long) * bits;
            out.push(((long >> shift) & mask) as u16);
        }
    } else {
        for i in 0..count {
            let bit = i * bits;
            let long_index = bit / 64;
            let shift = bit % 64;
            let mut value = (*data.get(long_index)? as u64) >> shift;
            if shift + bits > 64 {
                let next = *data.get(long_index + 1)? as u64;
                value |= next << (64 - shift);
            }
            out.push((value & mask) as u16);
        }
    }
    Some(out)
}

/// Decode an NBT nibble light array (`SkyLight`/`BlockLight`) into 4096
/// per-block levels. Unpacked 4096-byte arrays are accepted as well.
fn nibble_array(value: Option<&Value>) -> Option<Vec<u8>> {
    let Value::ByteArray(data) = value? else {
        return None;
    };
    let bytes = data.iter().map(|&b| b as u8).collect::<Vec<u8>>();
    let mut out = vec![0u8; 4096];
    if bytes.len() >= 4096 {
        out.copy_from_slice(&bytes[..4096]);
    } else if bytes.len() >= 2048 {
        for (index, slot) in out.iter_mut().enumerate() {
            let byte = bytes[index / 2];
            *slot = if index % 2 == 0 {
                byte & 0xf
            } else {
                byte >> 4
            };
        }
    } else {
        return None;
    }
    Some(out)
}

fn parse_biome_section(section: &HashMap<String, Value>, section_y: i32, chunk: &mut Chunk) {
    let Some(Value::Compound(biomes)) = section.get("biomes") else {
        return;
    };
    let Some(Value::List(palette)) = biomes.get("palette") else {
        return;
    };
    let names = palette.iter().filter_map(palette_name).collect::<Vec<_>>();
    if names.is_empty() {
        return;
    }
    let kinds = names
        .iter()
        .map(|name| BiomeTint::from_name(name))
        .collect::<Vec<_>>();
    let indices = match biomes.get("data") {
        Some(Value::LongArray(data)) => {
            unpack_indices(data, bits_for_palette(names.len()), 64).unwrap_or_default()
        }
        _ => vec![0; 64],
    };
    let cells = (0..64)
        .map(|index| {
            indices
                .get(index as usize)
                .and_then(|i| kinds.get(*i as usize))
                .copied()
                .unwrap_or(BiomeTint::Plains)
        })
        .collect();
    chunk.section_biomes.insert(section_y, cells);
}

fn parse_section(section: &HashMap<String, Value>, world: &mut World, chunk: &mut Chunk) {
    let Some(y) = byte(section.get("Y")) else {
        return;
    };
    let (palette, data) = if let Some(Value::Compound(block_states)) = section.get("block_states") {
        (block_states.get("palette"), block_states.get("data"))
    } else {
        (section.get("Palette"), section.get("BlockStates"))
    };
    let Some(palette) = palette else {
        return;
    };
    let Value::List(palette) = palette else {
        return;
    };
    let names = palette.iter().filter_map(palette_name).collect::<Vec<_>>();
    if names.is_empty() {
        return;
    }
    let local_map = names
        .iter()
        .map(|name| world.palette_index(name))
        .collect::<Vec<_>>();
    let indices = match data {
        Some(Value::LongArray(data)) => {
            unpack_indices(data, bits_for_palette(names.len()), 4096).unwrap_or_default()
        }
        _ => vec![0; 4096],
    };
    if indices.len() < 4096 {
        return;
    }
    let blocks = indices
        .iter()
        .map(|index| local_map.get(*index as usize).copied().unwrap_or(0))
        .collect();
    let sky_light = nibble_array(section.get("SkyLight").or_else(|| section.get("sky_light")))
        .unwrap_or_else(|| vec![0; 4096]);
    let block_light = nibble_array(
        section
            .get("BlockLight")
            .or_else(|| section.get("block_light")),
    )
    .unwrap_or_else(|| vec![0; 4096]);

    chunk.sections.insert(
        y,
        Section {
            blocks,
            sky_light,
            block_light,
        },
    );
    parse_biome_section(section, y, chunk);
}

fn parse_chunk(value: Value, world: &mut World) -> Option<Chunk> {
    let Value::Compound(root) = value else {
        return None;
    };
    // 1.16 wraps everything in `Level`; 1.18+ stores fields at the root.
    let level = match root.get("Level") {
        Some(Value::Compound(level)) => level,
        _ => &root,
    };
    let sections = level
        .get("Sections")
        .or_else(|| level.get("sections"))
        .and_then(|sections| match sections {
            Value::List(sections) => Some(sections),
            _ => None,
        })?;

    let mut chunk = Chunk {
        sections: HashMap::new(),
        legacy_biomes: Vec::new(),
        section_biomes: HashMap::new(),
    };
    for section in sections {
        if let Value::Compound(section) = section {
            parse_section(section, world, &mut chunk);
        }
    }

    if let Some(Value::IntArray(biomes)) = level.get("Biomes") {
        chunk.legacy_biomes = biomes
            .iter()
            .map(|id| BiomeTint::from_legacy_id(*id))
            .collect();
    }

    if chunk.sections.is_empty() {
        None
    } else {
        Some(chunk)
    }
}

fn read_gzip_nbt(path: &Path) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut decoder = flate2::read::GzDecoder::new(file);
    fastnbt::from_reader(&mut decoder).ok()
}

fn spawn_from_player(value: &Value) -> Option<Spawn> {
    let Value::Compound(player) = value else {
        return None;
    };
    let pos = match player.get("Pos") {
        Some(Value::List(values)) => values
            .iter()
            .filter_map(|v| match v {
                Value::Double(d) => Some(*d),
                _ => None,
            })
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    if pos.len() < 3 {
        return None;
    }
    let rotation = match player.get("Rotation") {
        Some(Value::List(values)) => values
            .iter()
            .filter_map(|v| match v {
                Value::Float(f) => Some(*f),
                _ => None,
            })
            .collect::<Vec<_>>(),
        _ => vec![0.0, 0.0],
    };
    Some(Spawn {
        // `Pos` is at the feet; move to the eye so the flycam starts where the
        // player was looking from.
        pos: Vec3::new(pos[0] as f32, pos[1] as f32 + 1.62, pos[2] as f32),
        yaw: rotation.first().copied().unwrap_or(0.0),
        pitch: rotation.get(1).copied().unwrap_or(0.0),
    })
}

fn load_player_spawn(save: &Path) -> Option<Spawn> {
    // Legacy saves keep player data in `players/data`, modern ones in
    // `playerdata`. The bundled POC world uses the latter.
    for dir in [save.join("playerdata"), save.join("players/data")] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "dat")
                && !path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().ends_with("_old"))
                && let Some(value) = read_gzip_nbt(&path)
                && let Some(spawn) = spawn_from_player(&value)
            {
                return Some(spawn);
            }
        }
    }
    // level.dat may embed the single-player `Player` compound.
    let level = read_gzip_nbt(&save.join("level.dat"))?;
    let Value::Compound(root) = level else {
        return None;
    };
    let data = root.get("Data")?;
    let Value::Compound(data) = data else {
        return None;
    };
    data.get("Player").and_then(spawn_from_player)
}

fn load_level_spawn(save: &Path) -> Option<Spawn> {
    let level = read_gzip_nbt(&save.join("level.dat"))?;
    let Value::Compound(root) = level else {
        return None;
    };
    let Value::Compound(data) = root.get("Data")? else {
        return None;
    };
    let x = int_value(data.get("SpawnX"))?;
    let y = int_value(data.get("SpawnY"))?;
    let z = int_value(data.get("SpawnZ"))?;
    Some(Spawn {
        pos: Vec3::new(x as f32 + 0.5, y as f32 + 1.62, z as f32 + 0.5),
        yaw: 0.0,
        pitch: 0.0,
    })
}

fn int_value(value: Option<&Value>) -> Option<i32> {
    match value? {
        Value::Int(v) => Some(*v),
        Value::Byte(v) => Some(*v as i32),
        Value::Short(v) => Some(*v as i32),
        _ => None,
    }
}

fn is_air(name: &str) -> bool {
    matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air" | "minecraft:structure_void"
    )
}

fn is_liquid(name: &str) -> bool {
    matches!(
        name,
        "minecraft:water"
            | "minecraft:flowing_water"
            | "minecraft:lava"
            | "minecraft:flowing_lava"
            | "minecraft:bubble_column"
    )
}

/// Find the highest solid surface at `(x, z)` and put the eye one block above
/// it. Used for dimensions without player data.
fn surface_spawn(world: &World, base: Spawn) -> Option<Spawn> {
    let (min_y, max_y) = world.section_y_range()?;
    let x = base.pos.x.floor() as i32;
    let z = base.pos.z.floor() as i32;
    for y in ((min_y * 16)..=(max_y * 16 + 15)).rev() {
        let Some(name) = world.block_name_at(IVec3::new(x, y, z)) else {
            continue;
        };
        if is_air(name) || is_liquid(name) {
            continue;
        }
        return Some(Spawn {
            pos: Vec3::new(x as f32 + 0.5, y as f32 + 1.0 + 1.62, z as f32 + 0.5),
            ..base
        });
    }
    None
}

fn region_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "mca"))
        .collect::<Vec<_>>();
    files.sort();
    files
}

fn chunk_center(pos: Vec3) -> IVec2 {
    IVec2::new(
        (pos.x.floor() as i32).div_euclid(16),
        (pos.z.floor() as i32).div_euclid(16),
    )
}

/// Load all chunks within `radius` chunks of the dimension spawn.
pub fn load_world(
    save: &Path,
    dimension: Dimension,
    radius: i32,
) -> std::io::Result<(World, Spawn)> {
    let mut spawn = match dimension {
        Dimension::Overworld => load_player_spawn(save)
            .or_else(|| load_level_spawn(save))
            .unwrap_or_else(|| dimension.fallback_spawn()),
        _ => dimension.fallback_spawn(),
    };
    let center = chunk_center(spawn.pos);
    let mut world = World::new();

    let region_dir = dimension
        .region_dirs(save)
        .into_iter()
        .find(|dir| !region_files(dir).is_empty());
    let Some(region_dir) = region_dir else {
        eprintln!(
            "{}: no region files found (looked in {})",
            dimension.name(),
            dimension
                .region_dirs(save)
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        return Ok((world, spawn));
    };

    let files = region_files(&region_dir)
        .into_iter()
        .filter_map(|path| {
            let name = path.file_stem()?.to_str()?;
            let mut parts = name.split('.');
            parts.next()?; // "r"
            let rx = parts.next()?.parse::<i32>().ok()?;
            let rz = parts.next()?.parse::<i32>().ok()?;
            Some(((rx, rz), path))
        })
        .collect::<HashMap<(i32, i32), PathBuf>>();

    let mut regions: HashMap<(i32, i32), Region<BufReader<File>>> = HashMap::new();
    for cz in (center.y - radius)..=(center.y + radius) {
        for cx in (center.x - radius)..=(center.x + radius) {
            let rx = cx.div_euclid(32);
            let rz = cz.div_euclid(32);
            let Some(path) = files.get(&(rx, rz)) else {
                continue;
            };
            if let std::collections::hash_map::Entry::Vacant(entry) = regions.entry((rx, rz)) {
                let Ok(file) = File::open(path) else {
                    continue;
                };
                let Ok(region) = Region::from_stream(BufReader::new(file)) else {
                    continue;
                };
                entry.insert(region);
            }
            let Some(region) = regions.get_mut(&(rx, rz)) else {
                continue;
            };
            let Ok(Some(bytes)) =
                region.read_chunk(cx.rem_euclid(32) as usize, cz.rem_euclid(32) as usize)
            else {
                continue;
            };
            let Ok(value) = fastnbt::from_bytes::<Value>(&bytes) else {
                continue;
            };
            if let Some(chunk) = parse_chunk(value, &mut world) {
                world.chunks.insert(IVec2::new(cx, cz), chunk);
            }
        }
    }

    if dimension != Dimension::Overworld
        && !world.chunks.is_empty()
        && let Some(surface) = surface_spawn(&world, spawn)
    {
        spawn = surface;
    }

    eprintln!(
        "{}: loaded {} chunks, {} block names around chunk {:?} (from {})",
        dimension.name(),
        world.chunks.len(),
        world.palette.len(),
        center,
        region_dir.display()
    );
    Ok((world, spawn))
}
