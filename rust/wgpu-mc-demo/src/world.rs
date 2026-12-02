//! Minimal read-only Anvil/NBT world loader for the occlusion demo.
//!
//! The demo only needs the overworld block states around the camera; it does
//! not need entities, light, biomes or chunk generation. Sections are stored
//! as 4096 world-palette indices in YZX order and resolved to engine block
//! indices after `BlockManager` registration.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use fastanvil::Region;
use fastnbt::Value;
use glam::{IVec2, IVec3, Vec3};

pub struct Section {
    /// World-palette index per block, YZX order.
    pub blocks: Vec<u16>,
}

pub struct Chunk {
    pub sections: HashMap<i32, Section>,
}

pub struct World {
    pub chunks: HashMap<IVec2, Chunk>,
    /// Index 0 is always air.
    pub palette: Vec<String>,
    name_to_index: HashMap<String, u16>,
}

pub struct Spawn {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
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
        let x = pos.x.rem_euclid(16) as usize;
        let y = pos.y.rem_euclid(16) as usize;
        let z = pos.z.rem_euclid(16) as usize;
        section.blocks.get(y * 256 + z * 16 + x).copied()
    }

    pub fn section(&self, pos: IVec3) -> Option<&Section> {
        self.chunks
            .get(&IVec2::new(pos.x, pos.z))
            .and_then(|chunk| chunk.sections.get(&pos.y))
    }
}

fn byte(value: Option<&Value>) -> Option<i32> {
    match value {
        Some(Value::Byte(v)) => Some(*v as i32),
        _ => None,
    }
}

/// Palette entries in 26.3 are either a bare string or a compound whose block
/// name lives under `id` (with variants) or an empty key (no properties).
fn palette_name(value: &Value) -> Option<&str> {
    match value {
        Value::String(name) => Some(name),
        Value::Compound(map) => map
            .get("id")
            .or_else(|| map.get(""))
            .and_then(|name| match name {
                Value::String(name) => Some(name.as_str()),
                _ => None,
            }),
        _ => None,
    }
}

fn parse_chunk(value: Value, world: &mut World, chunk: &mut Chunk) {
    let Value::Compound(root) = value else {
        return;
    };
    let Some(Value::List(sections)) = root.get("sections") else {
        return;
    };
    for section in sections {
        let Value::Compound(section) = section else {
            continue;
        };
        let Some(y) = byte(section.get("Y")) else {
            continue;
        };
        let Some(Value::Compound(block_states)) = section.get("block_states") else {
            continue;
        };
        let Some(Value::List(palette)) = block_states.get("palette") else {
            continue;
        };
        let names = palette.iter().filter_map(palette_name).collect::<Vec<_>>();
        if names.is_empty() {
            continue;
        }
        let local_map = names
            .iter()
            .map(|name| world.palette_index(name))
            .collect::<Vec<_>>();
        let indices = match block_states.get("data") {
            Some(Value::LongArray(data)) => {
                fastanvil::expand_blockstates(data.as_ref(), names.len())
            }
            // A single-entry palette stores no data array.
            _ => vec![0u16; 4096],
        };
        if indices.len() < 4096 {
            continue;
        }
        let blocks = indices[..4096]
            .iter()
            .map(|index| local_map.get(*index as usize).copied().unwrap_or(0))
            .collect();
        chunk.sections.insert(y, Section { blocks });
    }
}

fn load_player(save: &Path) -> Option<Spawn> {
    let players = save.join("players/data");
    let path = std::fs::read_dir(players)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "dat"))?;
    let file = File::open(path).ok()?;
    let mut decoder = flate2::read::GzDecoder::new(file);
    let value: Value = fastnbt::from_reader(&mut decoder).ok()?;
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
        _ => return None,
    };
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
    if pos.len() < 3 {
        return None;
    }
    Some(Spawn {
        // `Pos` is at the feet; move to the eye so the flycam starts where the
        // player was looking from.
        pos: Vec3::new(pos[0] as f32, pos[1] as f32 + 1.62, pos[2] as f32),
        yaw: rotation.first().copied().unwrap_or(0.0),
        pitch: rotation.get(1).copied().unwrap_or(0.0),
    })
}

/// Load all chunks within `radius` chunks of the player.
pub fn load_world(save: &Path, radius: i32) -> std::io::Result<(World, Spawn)> {
    let spawn = load_player(save).unwrap_or(Spawn {
        pos: Vec3::new(0.0, 80.0, 0.0),
        yaw: 0.0,
        pitch: 0.0,
    });
    let center = IVec2::new(
        (spawn.pos.x.floor() as i32).div_euclid(16),
        (spawn.pos.z.floor() as i32).div_euclid(16),
    );
    let region_dir = save.join("dimensions/minecraft/overworld/region");
    let mut world = World::new();
    let mut regions: HashMap<(i32, i32), Region<BufReader<File>>> = HashMap::new();

    for cz in (center.y - radius)..=(center.y + radius) {
        for cx in (center.x - radius)..=(center.x + radius) {
            let rx = cx.div_euclid(32);
            let rz = cz.div_euclid(32);
            let tx = cx.rem_euclid(32) as usize;
            let tz = cz.rem_euclid(32) as usize;
            let path: PathBuf = region_dir.join(format!("r.{rx}.{rz}.mca"));
            if !path.exists() {
                continue;
            }
            if !regions.contains_key(&(rx, rz)) {
                let Ok(file) = File::open(&path) else {
                    continue;
                };
                let Ok(region) = Region::from_stream(BufReader::new(file)) else {
                    continue;
                };
                regions.insert((rx, rz), region);
            }
            let Some(region) = regions.get_mut(&(rx, rz)) else {
                continue;
            };
            let Ok(Some(bytes)) = region.read_chunk(tx, tz) else {
                continue;
            };
            let Ok(value) = fastnbt::from_bytes::<Value>(&bytes) else {
                continue;
            };
            let mut chunk = Chunk {
                sections: HashMap::new(),
            };
            parse_chunk(value, &mut world, &mut chunk);
            if !chunk.sections.is_empty() {
                world.chunks.insert(IVec2::new(cx, cz), chunk);
            }
        }
    }
    eprintln!(
        "loaded {} chunks, {} block names around chunk {:?}",
        world.chunks.len(),
        world.palette.len(),
        center
    );
    Ok((world, spawn))
}
