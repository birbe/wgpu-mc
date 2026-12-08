use std::collections::HashMap;

use wgpu_mc::mesher::{
    block_index, mesh_fluid, pack_fluid_word, FlatTint, GpuFluidVisual, MeshSink, ModelSource,
    NeighborhoodView, VERTEX_WORDS,
};

struct TestTable;

impl ModelSource for TestTable {
    fn model(&self, _state: u32) -> Option<wgpu_mc::mesher::GpuModel> {
        None
    }

    fn face(&self, _index: usize) -> wgpu_mc::mesher::GpuFace {
        wgpu_mc::mesher::GpuFace::empty()
    }
}

fn fluid_visuals() -> [GpuFluidVisual; 3] {
    let mut visuals = [GpuFluidVisual::default(); 3];
    visuals[1] = GpuFluidVisual {
        still_layer: 0,
        flowing_layer: 1,
        overlay_layer: u32::MAX,
        render_layer: 2,
        flags: 3,
        still_width: 16,
        still_height: 16,
        flowing_width: 16,
        flowing_height: 16,
        ..Default::default()
    };
    visuals
}

struct TestNeighborhood {
    cells: HashMap<[i32; 3], u32>,
}

impl NeighborhoodView for TestNeighborhood {
    fn state(&self, _p: [i32; 3]) -> u32 {
        0
    }

    fn fluid_state(&self, p: [i32; 3]) -> u32 {
        self.cells.get(&p).copied().unwrap_or(0)
    }

    fn light(&self, _p: [i32; 3]) -> u32 {
        0xf0
    }

    fn occlusion_state(&self, _p: [i32; 3]) -> u32 {
        0
    }

    fn tint_color(&self) -> u32 {
        0xffff_ffff
    }
}

#[derive(Default)]
struct TestSink {
    vertices: Vec<[u32; VERTEX_WORDS]>,
    indices: Vec<u32>,
}

impl MeshSink for TestSink {
    fn reserve_face(&mut self, _layer: u32) -> Option<(u32, u32)> {
        Some((self.vertices.len() as u32, self.indices.len() as u32))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], _layer: u32) {
        let index = index as usize;
        if self.vertices.len() <= index {
            self.vertices.resize(index + 1, [0; VERTEX_WORDS]);
        }
        self.vertices[index] = words;
    }

    fn write_index(&mut self, index: u32, value: u32, _layer: u32) {
        let index = index as usize;
        if self.indices.len() <= index {
            self.indices.resize(index + 1, 0);
        }
        self.indices[index] = value;
    }
}

fn top_heights(sink: &TestSink, block_y: i32) -> Vec<i32> {
    // The top face is emitted first; its four vertices are the first four.
    let base = block_y * 16;
    sink.vertices[..4]
        .iter()
        .map(|words| ((words[0] >> 8) & 0xff) as i32 - (base & 0xff))
        .collect()
}

#[test]
fn flat_pool_has_a_level_surface() {
    let mut cells = HashMap::new();
    for z in 4..=6 {
        for x in 4..=6 {
            cells.insert([x, 5, z], pack_fluid_word(1, 8, 255, 0));
        }
    }
    let neighborhood = TestNeighborhood { cells };
    let mut sink = TestSink::default();
    mesh_fluid(
        &neighborhood,
        &TestTable,
        block_index(5, 5, 5),
        &mut sink,
        &FlatTint,
        2,
        &fluid_visuals(),
    );
    assert_eq!(top_heights(&sink, 5), vec![14, 14, 14, 14]);
}

#[test]
fn water_top_emits_a_reversed_underside() {
    let mut cells = HashMap::new();
    for z in 4..=6 {
        for x in 4..=6 {
            cells.insert([x, 5, z], pack_fluid_word(1, 8, 255, 0));
        }
    }
    let neighborhood = TestNeighborhood { cells };
    let mut sink = TestSink::default();
    mesh_fluid(
        &neighborhood,
        &TestTable,
        block_index(5, 5, 5),
        &mut sink,
        &FlatTint,
        2,
        &fluid_visuals(),
    );

    // The center cell has a top face, its underwater duplicate, and a bottom
    // face (12 vertices / 18 indices in that order).
    assert_eq!(sink.vertices.len(), 12);
    // Duplicate quad starts at vertex 4 and must be wound the opposite way
    // from QUAD_INDICES [1, 3, 0, 2, 3, 1].
    assert_eq!(&sink.indices[6..12], &[4, 7, 5, 5, 7, 6]);
}

#[test]
fn lower_east_neighbor_slopes_the_surface() {
    let mut cells = HashMap::new();
    for z in 4..=6 {
        for x in 4..=6 {
            cells.insert([x, 5, z], pack_fluid_word(1, 4, 255, 0));
        }
    }
    // The cell is a mid-flow height (7/16); its east neighbour is nearly dry
    // (2/16). The east corners should follow the lower neighbour.
    cells.insert([6, 5, 5], pack_fluid_word(1, 1, 255, 0));
    let neighborhood = TestNeighborhood { cells };
    let mut sink = TestSink::default();
    mesh_fluid(
        &neighborhood,
        &TestTable,
        block_index(5, 5, 5),
        &mut sink,
        &FlatTint,
        2,
        &fluid_visuals(),
    );
    let heights = top_heights(&sink, 5);
    assert_eq!(heights[0], 7, "north-west corner stays at the flowing level");
    assert_eq!(heights[1], 7, "south-west corner stays at the flowing level");
    assert!(heights[2] < heights[0], "south-east corner slopes down");
    assert!(heights[3] < heights[0], "north-east corner slopes down");
}

#[test]
fn fluid_with_matching_fluid_above_is_full_height() {
    let mut cells = HashMap::new();
    cells.insert([5, 5, 5], pack_fluid_word(1, 4, 255, 0));
    cells.insert([5, 6, 5], pack_fluid_word(1, 8, 255, 0));
    let neighborhood = TestNeighborhood { cells };
    let mut sink = TestSink::default();
    mesh_fluid(
        &neighborhood,
        &TestTable,
        block_index(5, 5, 5),
        &mut sink,
        &FlatTint,
        2,
        &fluid_visuals(),
    );
    let full_y = (5 * 16 + 16) & 0xff;
    assert!(
        sink.vertices
            .iter()
            .any(|words| ((words[0] >> 8) & 0xff) as i32 == full_y),
        "side faces should reach the top of the block"
    );
}
