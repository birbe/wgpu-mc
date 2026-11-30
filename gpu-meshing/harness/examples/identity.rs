use gpu_meshing_harness::gpu_driven::load_scene;
use gpu_meshing_harness::real_models::AssetStore;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let assets = AssetStore::auto_detect()?;
    let scene = load_scene(
        std::path::Path::new("/Users/river/wgpu-mc/fabric/run/saves/NewWorld"),
        0,
        16,
        0,
        -64,
        128,
        Some((6256, 6256)),
        &assets,
    )?;
    let dims = scene.grid_dims;
    let origin = scene.grid_origin;
    println!(
        "grid dims={:?} origin={:?} sections={} mesh={}",
        dims,
        origin,
        scene.sections.len(),
        scene.mesh_indices.len()
    );
    for mi in [
        0usize,
        1,
        500,
        1200,
        scene.mesh_indices.len().saturating_sub(1),
    ] {
        if mi >= scene.mesh_indices.len() {
            continue;
        }
        let gi = scene.mesh_indices[mi];
        let ix = (gi % dims[0]) as i32;
        let iz = ((gi / dims[0]) % dims[2]) as i32;
        let iy = (gi / (dims[0] * dims[2])) as i32;
        let src = &scene.sections[mi];
        let grid = &scene.grid_sections[gi as usize];
        let expect = src.to_input();
        let eq = unsafe {
            std::slice::from_raw_parts((grid as *const _ as *const u8), std::mem::size_of_val(grid))
                == std::slice::from_raw_parts(
                    (&expect as *const _ as *const u8),
                    std::mem::size_of_val(&expect),
                )
        };
        println!(
            "mi={mi} gi={gi} coord=({},{},{}) source_origin=({},{},{}) bytes_equal={} grid_pal={} src_pal={}",
            origin[0] + ix,
            origin[1] + iy,
            origin[2] + iz,
            src.chunk_x,
            src.section_y,
            src.chunk_z,
            eq,
            grid.palette_len,
            expect.palette_len
        );
    }
    Ok(())
}
