use gpu_meshing_harness::real_models::{AssetStore, build_real_model_table};
use gpu_meshing_harness::world::StateRegistry;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let assets = AssetStore::auto_detect()?;
    println!("assets: {}", assets.source);
    let mut reg = StateRegistry::real();
    for key in [
        "minecraft:stone",
        "minecraft:grass_block|snowy=false",
        "minecraft:oak_stairs|facing=north,half=bottom,shape=straight,waterlogged=false",
        "minecraft:oak_fence|east=false,north=false,south=false,waterlogged=false,west=false",
        "minecraft:chest|facing=north,type=single,waterlogged=false",
        "minecraft:torch",
        "minecraft:water|level=0",
    ] {
        let name = key.split('|').next().unwrap();
        reg.intern(key, name);
    }
    let (_table, stats) = build_real_model_table(&assets, &reg)?;
    println!(
        "blockstates={} variant_keys={} multipart_cases={} states={} resolved={} missing={}",
        stats.blockstate_files,
        stats.variant_keys,
        stats.multipart_cases,
        stats.states_total,
        stats.states_resolved,
        stats.states_missing
    );
    println!(
        "models={} faces={} sprites={} missing_textures={} clamped_vertices={} table={} KiB",
        stats.models,
        stats.faces,
        stats.sprites,
        stats.missing_textures,
        stats.clamped_vertices,
        stats.table_bytes / 1024
    );
    Ok(())
}
