use gpu_meshing_harness::gpu_driven::load_scene;
use gpu_meshing_harness::real_models::AssetStore;
use shared_mesh::{MeshSink, Neighborhood, VERTEX_WORDS, mesh_block};

struct Count(u64);
impl MeshSink for Count {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        self.0 += 1;
        Some((0, 0))
    }
    fn write_vertex(&mut self, _i: u32, _w: [u32; VERTEX_WORDS]) {}
    fn write_index(&mut self, _i: u32, _v: u32) {}
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let assets = AssetStore::auto_detect()?;
    let scene = load_scene(
        std::path::Path::new("/Users/river/wgpu-mc/fabric/run/saves/NewWorld"),
        0,
        16,
        0,
        -64,
        319,
        Some((6256, 6256)),
        &assets,
    )?;
    let dims = scene.grid_dims;
    let origin = scene.grid_origin;
    let mut total = 0u64;
    let mut nonempty = 0usize;
    let mut max = 0u64;
    for &gi in &scene.mesh_indices {
        let ix = (gi % dims[0]) as i32;
        let iz = ((gi / dims[0]) % dims[2]) as i32;
        let iy = (gi / (dims[0] * dims[2])) as i32;
        let n = Neighborhood {
            center: &scene.grid_sections[gi as usize],
            sections: &scene.grid_sections,
            dims: [dims[0] as i32, dims[1] as i32, dims[2] as i32],
            origin,
            coords: [origin[0] + ix, origin[1] + iy, origin[2] + iz],
        };
        let mut c = Count(0);
        for b in 0..4096 {
            mesh_block(&n, &scene.table, b, &mut c);
        }
        total += c.0;
        if c.0 > 0 {
            nonempty += 1;
        }
        max = max.max(c.0);
    }
    println!(
        "CPU grid total: sections={} nonempty={} faces={} max={}",
        scene.mesh_indices.len(),
        nonempty,
        total,
        max
    );
    Ok(())
}
