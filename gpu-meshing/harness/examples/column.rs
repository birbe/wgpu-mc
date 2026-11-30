use gpu_meshing_harness::world::{LoadOptions, discover_region_dirs, load_world};
use shared_mesh::block_state;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let world = std::path::Path::new("/Users/river/wgpu-mc/fabric/run/saves/NewWorld");
    let region = discover_region_dirs(world).into_iter().next().unwrap().0;
    let (cx, cz): (i32, i32) = (6259, 6269);
    let loaded = load_world(&LoadOptions {
        region_dir: region,
        region_filter: Some(vec![format!(
            "r.{}.{}",
            cx.div_euclid(32),
            cz.div_euclid(32)
        )]),
        max_regions: None,
        target_sections: 100_000,
        center_chunk: Some((cx, cz)),
        chunk_radius: 0,
        keep_non_air: true,
    })?;
    let names: Vec<&str> = loaded
        .registry
        .states
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    let lx = 8;
    let lz = 8;
    let mut states = Vec::new();
    for y in (-64_i32..=128).rev() {
        let sy = y.div_euclid(16) as i8;
        let ly = y.rem_euclid(16);
        let Some(s) = loaded
            .sections
            .iter()
            .find(|s| s.chunk_x == cx && s.chunk_z == cz && s.section_y == sy)
        else {
            states.push((y, sy, ly, 0u32, "missing-section"));
            continue;
        };
        let input = s.to_input();
        let state = block_state(&input, [lx, ly, lz]);
        let name = if state == 0 {
            "minecraft:air"
        } else {
            names.get(state as usize - 1).copied().unwrap_or("?")
        };
        states.push((y, sy, ly, state, name));
    }
    let surface = states
        .iter()
        .find(|(_, _, _, _, name)| *name != "minecraft:air" && *name != "missing-section")
        .copied()
        .unwrap_or((0, 0, 0, 0, "none"));
    println!(
        "surface at y={} {} (sy={} ly={})",
        surface.0, surface.4, surface.1, surface.2
    );
    for (y, sy, ly, state, name) in states
        .iter()
        .filter(|(y, _, _, _, _)| *y <= surface.0 + 2 && *y >= surface.0 - 12)
    {
        println!("y={y:4} sy={sy:3} ly={ly:2} state={state:5} {name}");
    }
    println!("loaded sections: {}", loaded.sections.len());
    Ok(())
}
