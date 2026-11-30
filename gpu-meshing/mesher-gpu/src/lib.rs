//! rust-gpu compute kernel: one invocation meshes one block of a 16^3 section.
//!
//! The kernel calls the exact same [`shared_mesh::mesh_block`] traversal and
//! encoding helpers as the CPU reference. Only face/vertex reservation is
//! GPU-specific (atomics on two counters).

#![cfg_attr(target_arch = "spirv", no_std)]
// `target_arch = "spirv"` (and the `#[spirv]` macro's internal cfgs) only
// exist when rust-gpu builds this crate; plain `cargo check --workspace` on the
// host otherwise warns about the unknown cfg value.
#![allow(unexpected_cfgs)]

use shared_mesh::{
    BLOCK_COUNT, COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX, INDICES_PER_FACE,
    MAX_INDICES, MAX_VERTICES, MeshSink, ModelTable, SectionInput, VERTEX_WORDS, VERTICES_PER_FACE,
    mesh_block,
};
use spirv_std::arch::atomic_i_add;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

struct GpuSink<'a> {
    vertices: &'a mut [u32],
    indices: &'a mut [u32],
    counters: &'a mut [u32],
}

impl MeshSink for GpuSink<'_> {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        let vertex_base = unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut self.counters[COUNTER_VERTEX], VERTICES_PER_FACE)
        };
        let index_base = unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut self.counters[COUNTER_INDEX], INDICES_PER_FACE)
        };

        if vertex_base as usize + VERTICES_PER_FACE as usize > self.vertices.len() / VERTEX_WORDS
            || index_base as usize + INDICES_PER_FACE as usize > self.indices.len()
        {
            self.counters[COUNTER_OVERFLOW] = 1;
            return None;
        }

        unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut self.counters[COUNTER_FACE], 1);
        }
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS]) {
        let base = index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32) {
        self.indices[index as usize] = value;
    }
}

#[spirv(compute(threads(64)))]
pub fn main(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] section: &SectionInput,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counters: &mut [u32],
) {
    let block = global_id.x as usize;
    if block >= BLOCK_COUNT {
        return;
    }

    let mut sink = GpuSink {
        vertices: out_vertices,
        indices: out_indices,
        counters,
    };
    mesh_block(section, table, block, &mut sink);
}

// Keep the buffer-capacity constants referenced from the shader so the SPIR-V
// and the host-side allocations cannot silently diverge.
const _: () = {
    assert!(MAX_VERTICES % VERTICES_PER_FACE as usize == 0);
    assert!(MAX_INDICES == MAX_VERTICES / 4 * 6);
};
