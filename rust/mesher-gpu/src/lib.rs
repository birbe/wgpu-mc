//! rust-gpu compute kernels for the shared section mesher.
//!
//! * `main` meshes one section (used by the small correctness harness).
//! * `main_batch` meshes a batch of sections in one dispatch; each section
//!   owns a fixed output slot so the host can read back and compare sections
//!   independently.
//!
//! Both call the exact same [`shared_mesh::mesh_block`] traversal and encoding
//! helpers as the CPU reference. Only face/vertex reservation is GPU-specific
//! (atomics on two per-section counters).

#![cfg_attr(target_arch = "spirv", no_std)]
// `target_arch = "spirv"` (and the `#[spirv]` macro's internal cfgs) only
// exist when rust-gpu builds this crate; plain `cargo check --workspace` on the
// host otherwise warns about the unknown cfg value.
#![allow(unexpected_cfgs)]

use shared_mesh::{
    BLOCK_COUNT, COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX, INDICES_PER_FACE,
    MAX_INDICES, MAX_VERTICES, MeshSink, ModelTable, Neighborhood, SectionInput, VERTEX_WORDS,
    VERTICES_PER_FACE, mesh_block,
};
use spirv_std::arch::atomic_i_add;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

struct GpuSink<'a> {
    vertices: &'a mut [u32],
    indices: &'a mut [u32],
    counters: &'a mut [u32],
    vertex_word_offset: usize,
    index_offset: usize,
    counter_offset: usize,
    vertex_capacity: u32,
    index_capacity: u32,
}

impl GpuSink<'_> {
    #[inline]
    fn atomic_add(&mut self, counter: usize, value: u32) -> u32 {
        unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut self.counters[self.counter_offset + counter], value)
        }
    }
}

impl MeshSink for GpuSink<'_> {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        let vertex_base = self.atomic_add(COUNTER_VERTEX, VERTICES_PER_FACE);
        let index_base = self.atomic_add(COUNTER_INDEX, INDICES_PER_FACE);

        if vertex_base + VERTICES_PER_FACE > self.vertex_capacity
            || index_base + INDICES_PER_FACE > self.index_capacity
        {
            self.counters[self.counter_offset + COUNTER_OVERFLOW] = 1;
            return None;
        }

        self.atomic_add(COUNTER_FACE, 1);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS]) {
        let base = self.vertex_word_offset + index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32) {
        self.indices[self.index_offset + index as usize] = value;
    }
}

struct CountSink {
    faces: u32,
}

impl MeshSink for CountSink {
    fn reserve_face(&mut self) -> Option<(u32, u32)> {
        self.faces += 1;
        Some((0, 0))
    }
    fn write_vertex(&mut self, _index: u32, _words: [u32; VERTEX_WORDS]) {}
    fn write_index(&mut self, _index: u32, _value: u32) {}
}

#[spirv(compute(threads(64)))]
pub fn main_batch_grid_count(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] counters: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] params: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] mesh_indices: &[u32],
) {
    let mesh_count = params[0] as usize;
    let dims = [params[5] as i32, params[6] as i32, params[7] as i32];
    let origin = [params[8] as i32, params[9] as i32, params[10] as i32];
    let gid = global_id.x as usize + params[11] as usize * BLOCK_COUNT;
    if gid >= mesh_count * BLOCK_COUNT {
        return;
    }
    let mesh_i = gid / BLOCK_COUNT;
    let block = gid % BLOCK_COUNT;
    let grid_index = mesh_indices[mesh_i] as usize;
    let ix = (grid_index % dims[0] as usize) as i32;
    let iz = ((grid_index / dims[0] as usize) % dims[2] as usize) as i32;
    let iy = (grid_index / (dims[0] as usize * dims[2] as usize)) as i32;
    let neighborhood = Neighborhood {
        center: &sections[grid_index],
        sections,
        dims,
        origin,
        coords: [origin[0] + ix, origin[1] + iy, origin[2] + iz],
    };
    let mut sink = CountSink { faces: 0 };
    mesh_block(&neighborhood, table, block, &mut sink);
    if sink.faces > 0 {
        unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut counters[mesh_i * 4 + COUNTER_FACE], sink.faces);
        }
    }
}

#[spirv(compute(threads(64)))]
pub fn main_batch_grid_compact(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counters: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] mesh_indices: &[u32],
) {
    let mesh_count = params[0] as usize;
    let vertex_capacity = params[1];
    let index_capacity = params[2];
    let dims = [params[5] as i32, params[6] as i32, params[7] as i32];
    let origin = [params[8] as i32, params[9] as i32, params[10] as i32];
    let gid = global_id.x as usize + params[11] as usize * BLOCK_COUNT;
    if gid >= mesh_count * BLOCK_COUNT {
        return;
    }
    let mesh_i = gid / BLOCK_COUNT;
    let block = gid % BLOCK_COUNT;
    let grid_index = mesh_indices[mesh_i] as usize;
    let ix = (grid_index % dims[0] as usize) as i32;
    let iz = ((grid_index / dims[0] as usize) % dims[2] as usize) as i32;
    let iy = (grid_index / (dims[0] as usize * dims[2] as usize)) as i32;
    let neighborhood = Neighborhood {
        center: &sections[grid_index],
        sections,
        dims,
        origin,
        coords: [origin[0] + ix, origin[1] + iy, origin[2] + iz],
    };
    let mut sink = GpuSink {
        vertices: out_vertices,
        indices: out_indices,
        counters,
        vertex_word_offset: 0,
        index_offset: 0,
        counter_offset: mesh_i * 4,
        vertex_capacity,
        index_capacity,
    };
    mesh_block(&neighborhood, table, block, &mut sink);
}

#[spirv(compute(threads(64)))]
pub fn main(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counters: &mut [u32],
) {
    let block = global_id.x as usize;
    if block >= BLOCK_COUNT || sections.len() == 0 {
        return;
    }
    let section = &sections[0];

    let mut sink = GpuSink {
        vertices: out_vertices,
        indices: out_indices,
        counters,
        vertex_word_offset: 0,
        index_offset: 0,
        counter_offset: 0,
        vertex_capacity: MAX_VERTICES as u32,
        index_capacity: MAX_INDICES as u32,
    };
    let neighborhood = Neighborhood {
        center: section,
        sections,
        dims: [1, 1, 1],
        origin: [0, 0, 0],
        coords: [0, 0, 0],
    };
    mesh_block(&neighborhood, table, block, &mut sink);
}

#[spirv(compute(threads(64)))]
pub fn main_batch(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counters: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
) {
    // params[0] = number of live sections in this batch. The section buffer is
    // allocated for the maximum batch size, so the runtime array length alone
    // is not enough.
    let section_count = params[0] as usize;
    let vertex_capacity = params[1];
    let index_capacity = params[2];
    let vertex_slot_words = params[3] as usize;
    let index_slot_words = params[4] as usize;
    let gid = global_id.x as usize + params[11] as usize * BLOCK_COUNT;
    if gid >= section_count * BLOCK_COUNT {
        return;
    }

    let section_index = gid / BLOCK_COUNT;
    let block = gid % BLOCK_COUNT;

    let mut sink = GpuSink {
        vertices: out_vertices,
        indices: out_indices,
        counters,
        vertex_word_offset: section_index * vertex_slot_words,
        index_offset: section_index * index_slot_words,
        counter_offset: section_index * 4,
        vertex_capacity,
        index_capacity,
    };
    let neighborhood = Neighborhood {
        center: &sections[section_index],
        sections,
        dims: [1, 1, 1],
        origin: [0, 0, 0],
        coords: [0, 0, 0],
    };
    mesh_block(&neighborhood, table, block, &mut sink);
}

#[spirv(compute(threads(64)))]
pub fn main_batch_grid(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] table: &ModelTable,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] counters: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] mesh_indices: &[u32],
) {
    let mesh_count = params[0] as usize;
    let vertex_capacity = params[1];
    let index_capacity = params[2];
    let vertex_slot_words = params[3] as usize;
    let index_slot_words = params[4] as usize;
    let dims = [params[5] as i32, params[6] as i32, params[7] as i32];
    let origin = [params[8] as i32, params[9] as i32, params[10] as i32];

    let gid = global_id.x as usize;
    if gid >= mesh_count * BLOCK_COUNT {
        return;
    }
    let mesh_i = gid / BLOCK_COUNT;
    let block = gid % BLOCK_COUNT;
    let grid_index = mesh_indices[mesh_i] as usize;
    let ix = (grid_index % dims[0] as usize) as i32;
    let iz = ((grid_index / dims[0] as usize) % dims[2] as usize) as i32;
    let iy = (grid_index / (dims[0] as usize * dims[2] as usize)) as i32;
    let coords = [origin[0] + ix, origin[1] + iy, origin[2] + iz];
    let neighborhood = Neighborhood {
        center: &sections[grid_index],
        sections,
        dims,
        origin,
        coords,
    };

    let mut sink = GpuSink {
        vertices: out_vertices,
        indices: out_indices,
        counters,
        vertex_word_offset: mesh_i * vertex_slot_words,
        index_offset: mesh_i * index_slot_words,
        counter_offset: mesh_i * 4,
        vertex_capacity,
        index_capacity,
    };
    mesh_block(&neighborhood, table, block, &mut sink);
}

const _: () = {
    assert!(MAX_VERTICES % VERTICES_PER_FACE as usize == 0);
    assert!(MAX_INDICES == MAX_VERTICES / 4 * 6);
};

/// Renderer count pass: three layers share one neighbourhood. Only the small
/// counter buffer is read by the host; geometry stays on the device.
#[spirv(compute(threads(64)))]
pub fn engine_count(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] models: &[shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] faces: &[shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] counters: &mut [u32],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= 3 {
        return;
    }
    let neighborhood = Neighborhood {
        center: &sections[13],
        sections,
        dims: [3, 3, 3],
        origin: [-1, -1, -1],
        coords: [0, 0, 0],
    };
    let table = shared_mesh::DirectModels { models, faces };
    let mut sink = CountSink { faces: 0 };
    shared_mesh::mesh_block_tinted(
        &neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &shared_mesh::FlatTint,
        id.y,
    );
    if sink.faces != 0 {
        unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut counters[id.y as usize * 4 + COUNTER_FACE], sink.faces);
        }
    }
}

/// Renderer emission pass. Each layer has exact, count-pass-sized output
/// ranges, with layer-local indices compatible with the scene allocator.
#[spirv(compute(threads(64)))]
pub fn engine_mesh(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] sections: &[SectionInput],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] models: &[shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] faces: &[shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tints: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] counters: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] params: &[u32],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= 3 {
        return;
    }
    let neighborhood = Neighborhood {
        center: &sections[13],
        sections,
        dims: [3, 3, 3],
        origin: [-1, -1, -1],
        coords: [0, 0, 0],
    };
    let table = shared_mesh::DirectModels { models, faces };
    let offset = id.y as usize * 4;
    let mut sink = GpuSink {
        vertices,
        indices,
        counters,
        vertex_word_offset: params[offset] as usize,
        index_offset: params[offset + 1] as usize,
        counter_offset: offset,
        vertex_capacity: params[offset + 2],
        index_capacity: params[offset + 3],
    };
    shared_mesh::mesh_block_tinted(
        &neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &shared_mesh::BlockTints { colors: tints },
        id.y,
    );
}
