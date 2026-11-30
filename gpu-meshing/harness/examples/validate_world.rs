use fastanvil::Region;
use fastnbt::Value;
use gpu_meshing_harness::world::{LoadOptions, load_world};
use std::fs::File;

fn palette_name(v: &Value) -> Option<&str> {
    match v {
        Value::String(s) => Some(s),
        Value::Compound(m) => ["id", "Name", ""].iter().find_map(|k| match m.get(*k) {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }),
        _ => None,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let region_dir = std::path::PathBuf::from(
        "/Users/river/wgpu-mc/fabric/run/saves/NewWorld/dimensions/minecraft/overworld/region",
    );
    let cx = 6259i32;
    let cz = 6269i32;
    let sy = 0i8;
    let loaded = load_world(&LoadOptions {
        region_dir: region_dir.clone(),
        region_filter: None,
        max_regions: None,
        target_sections: 1_000_000,
        center_chunk: Some((cx, cz)),
        chunk_radius: 1,
        keep_non_air: true,
    })?;
    println!(
        "loaded {} chunks {} sections",
        loaded.chunks,
        loaded.sections.len()
    );
    let src = loaded
        .sections
        .iter()
        .find(|s| s.chunk_x == cx && s.chunk_z == cz && s.section_y == sy)
        .expect("decoded section");
    let region_x = cx.div_euclid(32);
    let region_z = cz.div_euclid(32);
    let rx = cx - region_x * 32;
    let rz = cz - region_z * 32;
    let path = region_dir.join(format!("r.{region_x}.{region_z}.mca"));
    let mut region = Region::from_stream(File::open(path)?)?;
    let raw = region
        .read_chunk(rx as usize, rz as usize)?
        .expect("raw chunk");
    let value: Value = fastnbt::from_bytes(&raw)?;
    let Value::Compound(root) = value else {
        panic!()
    };
    let Value::List(sections) = root.get("sections").unwrap() else {
        panic!()
    };
    let raw_sec = sections
        .iter()
        .find_map(|v| {
            let Value::Compound(s) = v else { return None };
            match s.get("Y") {
                Some(Value::Byte(y)) if *y == sy => Some(s),
                _ => None,
            }
        })
        .expect("raw section");
    let Value::Compound(bs) = raw_sec.get("block_states").unwrap() else {
        panic!()
    };
    let Value::List(pal) = bs.get("palette").unwrap() else {
        panic!()
    };
    let data = match bs.get("data") {
        Some(Value::LongArray(a)) => Some(&a[..]),
        _ => None,
    };
    let bits = std::cmp::max(4, (usize::BITS - (pal.len() - 1).leading_zeros()) as usize);
    println!(
        "palette_len={} bits={} data_longs={:?}",
        pal.len(),
        bits,
        data.map(|d| d.len())
    );
    for (x, z, y) in [(8, 8, 0), (8, 8, 7), (8, 8, 15), (0, 0, 0), (15, 15, 15)] {
        let idx = (y << 8) | (z << 4) | x;
        let raw_name = if let Some(data) = data {
            let per = 64 / bits;
            let li = idx / per;
            let shift = (idx % per) * bits;
            let pi = ((data[li] as u64 >> shift) & ((1u64 << bits) - 1)) as usize;
            palette_name(&pal[pi]).unwrap_or("?").to_string()
        } else {
            palette_name(&pal[0]).unwrap_or("?").to_string()
        };
        let local = src.indices[idx] as usize;
        let state = if local < src.palette.len() {
            src.palette[local]
        } else {
            0
        };
        let decoded = if state == 0 {
            "minecraft:air".to_string()
        } else {
            loaded.registry.states[(state - 1) as usize].name.clone()
        };
        println!("x={x:2} y={y:2} z={z:2} idx={idx:4} raw={raw_name:28} decoded={decoded}");
    }
    Ok(())
}
