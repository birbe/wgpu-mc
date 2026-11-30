//! CPU reference meshing and order-independent GPU comparison helpers.

use shared_mesh::{
    INDICES_PER_FACE, MAX_INDICES, MAX_VERTICES, MeshSink, ModelTable, SectionInput, VERTEX_WORDS,
    VERTICES_PER_FACE, mesh_section,
};

#[derive(Default)]
pub struct CpuSink {
    pub vertices: Vec<[u32; VERTEX_WORDS]>,
    pub indices: Vec<u32>,
    pub overflow: bool,
}

impl CpuSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl MeshSink for CpuSink {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        let vertex_base = self.vertices.len() as u32;
        let index_base = self.indices.len() as u32;
        if vertex_base as usize + VERTICES_PER_FACE as usize > MAX_VERTICES
            || index_base as usize + INDICES_PER_FACE as usize > MAX_INDICES
        {
            self.overflow = true;
            return None;
        }
        self.vertices
            .resize(vertex_base as usize + VERTICES_PER_FACE as usize, [0; 4]);
        self.indices
            .resize(index_base as usize + INDICES_PER_FACE as usize, 0);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS]) {
        self.vertices[index as usize] = words;
    }

    fn write_index(&mut self, index: u32, value: u32) {
        self.indices[index as usize] = value;
    }
}

pub struct CpuMesh {
    pub vertices: Vec<[u32; VERTEX_WORDS]>,
    pub indices: Vec<u32>,
    pub overflow: bool,
}

impl CpuMesh {
    pub fn faces(&self) -> usize {
        self.vertices.len() / 4
    }

    pub fn bytes(&self) -> usize {
        self.vertices.len() * 16 + self.indices.len() * 4
    }
}

pub fn mesh_cpu(section: &SectionInput, table: &ModelTable) -> CpuMesh {
    let mut sink = CpuSink::new();
    mesh_section(section, table, &mut sink);
    CpuMesh {
        vertices: sink.vertices,
        indices: sink.indices,
        overflow: sink.overflow,
    }
}

pub struct Mismatch {
    pub summary: String,
    pub detail: String,
}

impl Mismatch {
    fn new(summary: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            detail: detail.into(),
        }
    }
}

pub fn compare(
    cpu: &CpuMesh,
    gpu_vertices: &[[u32; VERTEX_WORDS]],
    gpu_indices: &[u32],
    gpu_overflow: bool,
) -> Result<(), Mismatch> {
    if gpu_overflow {
        return Err(Mismatch::new(
            "GPU output overflow",
            "per-section output capacity exceeded",
        ));
    }
    if cpu.overflow {
        return Err(Mismatch::new(
            "CPU output overflow",
            "CPU reference output capacity exceeded",
        ));
    }
    if cpu.vertices.len() != gpu_vertices.len() {
        return Err(Mismatch::new(
            format!(
                "vertex count {} != {}",
                cpu.vertices.len(),
                gpu_vertices.len()
            ),
            String::new(),
        ));
    }
    if cpu.indices.len() != gpu_indices.len() {
        return Err(Mismatch::new(
            format!("index count {} != {}", cpu.indices.len(), gpu_indices.len()),
            String::new(),
        ));
    }

    let mut cv = cpu.vertices.clone();
    let mut gv = gpu_vertices.to_vec();
    cv.sort_unstable();
    gv.sort_unstable();
    if cv != gv {
        let pos = cv
            .iter()
            .zip(gv.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(Mismatch::new(
            "vertex multiset differs",
            format!(
                "first sorted diff at {pos}: cpu={:?} gpu={:?}",
                cv.get(pos),
                gv.get(pos)
            ),
        ));
    }

    let cq = sorted_quads(face_quads(&cpu.vertices));
    let gq = sorted_quads(face_quads(gpu_vertices));
    if cq != gq {
        let pos = cq
            .iter()
            .zip(gq.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(Mismatch::new(
            "per-face vertex-quad multiset differs",
            format!(
                "first sorted quad diff at {pos}: cpu={:?} gpu={:?}",
                cq.get(pos),
                gq.get(pos)
            ),
        ));
    }

    if !check_topology(&cpu.indices) {
        return Err(Mismatch::new(
            "CPU index topology is not [1,3,0,2,3,1]",
            String::new(),
        ));
    }
    if !check_topology(gpu_indices) {
        return Err(Mismatch::new(
            "GPU index topology is not [1,3,0,2,3,1]",
            String::new(),
        ));
    }

    Ok(())
}

pub fn face_quads(vertices: &[[u32; VERTEX_WORDS]]) -> Vec<[[u32; VERTEX_WORDS]; 4]> {
    vertices
        .chunks_exact(4)
        .map(|q| {
            let mut quad = [q[0], q[1], q[2], q[3]];
            quad.sort_unstable();
            quad
        })
        .collect()
}

pub fn sorted_quads(mut quads: Vec<[[u32; VERTEX_WORDS]; 4]>) -> Vec<[[u32; VERTEX_WORDS]; 4]> {
    quads.sort_unstable();
    quads
}

pub fn check_topology(indices: &[u32]) -> bool {
    const PATTERN: [u32; 6] = [1, 3, 0, 2, 3, 1];
    for chunk in indices.chunks_exact(6) {
        let base = *chunk.iter().min().unwrap();
        for (i, &value) in chunk.iter().enumerate() {
            if value.wrapping_sub(base) != PATTERN[i] {
                return false;
            }
        }
    }
    true
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
