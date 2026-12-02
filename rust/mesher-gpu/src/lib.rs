//! rust-gpu compute kernels for the shared section mesher.
//!
//! * `main` meshes one section (used by the small correctness harness).
//! * `main_batch` meshes a batch of sections in one dispatch; each section
//!   owns a fixed output slot so the host can read back and compare sections
//!   independently.
//!
//! Both call the exact same [`shared_mesh::mesh_block`] traversal and encoding
//! helpers as the CPU reference. Only reservation is GPU-specific: renderer
//! meshing atomically advances one `LayerCounter` per section and layer.

#![cfg_attr(target_arch = "spirv", no_std)]
// `target_arch = "spirv"` (and the `#[spirv]` macro's internal cfgs) only
// exist when rust-gpu builds this crate; plain `cargo check --workspace` on the
// host otherwise warns about the unknown cfg value.
#![allow(unexpected_cfgs)]

// The shared algorithm now lives in the renderer crate. `mesher_shared_only`
// (set by build.rs) removes the renderer-only half while compiling this module.
#[path = "../../wgpu-mc/src/mesher.rs"]
mod shared_mesh;

use shared_mesh::{
    BLOCK_COUNT, COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX, FluidNeighborhood,
    HALO_WORDS, HaloNeighborhood, INDICES_PER_FACE, LayerCounter, MAX_INDICES, MAX_VERTICES,
    MeshSink, ModelTable, Neighborhood, PARAMS_PER_JOB, RENDER_LAYER_COUNT, SectionInput,
    TranslucentCopy, VERTEX_WORDS, VERTICES_PER_FACE, mesh_block,
};
use spirv_std::arch::atomic_i_add;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// Single-buffer sink used by the harness kernels. Renderer meshing uses
/// `LayerSink`, which routes each face to a per-layer counter and output range.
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
    fn reserve_face(&mut self, _layer: u32) -> Option<(u32, u32)> {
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

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], _layer: u32) {
        let base = self.vertex_word_offset + index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32, _layer: u32) {
        self.indices[self.index_offset + index as usize] = value;
    }
}

struct CountSink {
    faces: u32,
}

impl MeshSink for CountSink {
    fn reserve_face(&mut self, _layer: u32) -> Option<(u32, u32)> {
        self.faces += 1;
        Some((0, 0))
    }
    fn write_vertex(&mut self, _index: u32, _words: [u32; VERTEX_WORDS], _layer: u32) {}
    fn write_index(&mut self, _index: u32, _value: u32, _layer: u32) {}
}

/// Multi-layer renderer sink. Layer counters and output ranges are flat arrays;
/// the model's layer index selects which counter slot receives each face.
struct LayerSink<'a> {
    vertices: &'a mut [u32],
    indices: &'a mut [u32],
    layer_counters: &'a mut [LayerCounter],
    job: usize,
    vertex_word_offset: usize,
    index_offset: usize,
    vertex_capacity: u32,
    index_capacity: u32,
}

impl LayerSink<'_> {
    #[inline]
    fn counter(&mut self, layer: u32) -> &mut LayerCounter {
        &mut self.layer_counters[self.job * RENDER_LAYER_COUNT + layer as usize]
    }

    #[inline]
    fn atomic_add(&mut self, layer: u32, counter: usize, value: u32) -> u32 {
        let slot = self.counter(layer);
        unsafe {
            if counter == COUNTER_VERTEX {
                atomic_i_add::<
                    u32,
                    { shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.vertex, value)
            } else if counter == COUNTER_INDEX {
                atomic_i_add::<
                    u32,
                    { shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.index, value)
            } else if counter == COUNTER_FACE {
                atomic_i_add::<
                    u32,
                    { shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.face, value)
            } else {
                atomic_i_add::<
                    u32,
                    { shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.overflow, value)
            }
        }
    }
}

impl MeshSink for LayerSink<'_> {
    fn reserve_face(&mut self, layer: u32) -> Option<(u32, u32)> {
        let vertex_base = self.atomic_add(layer, COUNTER_VERTEX, VERTICES_PER_FACE);
        let index_base = self.atomic_add(layer, COUNTER_INDEX, INDICES_PER_FACE);

        if vertex_base + VERTICES_PER_FACE > self.vertex_capacity
            || index_base + INDICES_PER_FACE > self.index_capacity
        {
            self.counter(layer).overflow = 1;
            return None;
        }

        self.atomic_add(layer, COUNTER_FACE, 1);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], _layer: u32) {
        let base = self.vertex_word_offset + index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32, _layer: u32) {
        self.indices[self.index_offset + index as usize] = value;
    }
}

const _: () = {
    assert!(MAX_VERTICES % VERTICES_PER_FACE as usize == 0);
    assert!(MAX_INDICES == MAX_VERTICES / 4 * 6);
};

/// Renderer count pass: one invocation per block and render layer. Only the
/// small layer-counter buffers are read by the host; geometry stays on device.
#[spirv(compute(threads(64)))]
pub fn engine_count(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] halo: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] models: &[shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] faces: &[shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] layer_counters: &mut [LayerCounter],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= RENDER_LAYER_COUNT as u32 {
        return;
    }
    // Each z index is one section in the batch; every section carries its own
    // one-block halo, so a whole batch shares one dispatch and readback.
    let job = id.z as usize;
    let neighborhood = HaloNeighborhood::new(halo, job * HALO_WORDS, 0xffff_ffff);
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
    // Fluids reuse the same model/face tables through a fluid-only neighbourhood.
    let fluid_neighborhood = FluidNeighborhood::new(halo, job * HALO_WORDS);
    shared_mesh::mesh_block_tinted(
        &fluid_neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &HaloFluidTint {
            cells: halo,
            base: job * HALO_WORDS,
        },
        id.y,
    );
    if sink.faces != 0 {
        let counter = &mut layer_counters[job * RENDER_LAYER_COUNT + id.y as usize];
        unsafe {
            atomic_i_add::<
                u32,
                { shared_mesh::ATOMIC_SCOPE_DEVICE },
                { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut counter.face, sink.faces);
        }
    }
}

/// Renderer emission pass. Every layer owns a vertex and index buffer
/// descriptor and writes exact, count-pass-sized ranges into it.
#[spirv(compute(threads(64)))]
pub fn engine_mesh(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] halo: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] models: &[shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] faces: &[shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tints: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] layer_counters: &mut [LayerCounter],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] params: &[u32],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= RENDER_LAYER_COUNT as u32 {
        return;
    }
    let job = id.z as usize;
    let neighborhood = HaloNeighborhood::new(halo, job * HALO_WORDS, 0xffff_ffff);
    let table = shared_mesh::DirectModels { models, faces };
    let offset = job * PARAMS_PER_JOB + id.y as usize * 4;
    let mut sink = LayerSink {
        vertices,
        indices,
        layer_counters,
        job,
        vertex_word_offset: params[offset] as usize,
        index_offset: params[offset + 1] as usize,
        vertex_capacity: params[offset + 2],
        index_capacity: params[offset + 3],
    };
    shared_mesh::mesh_block_tinted(
        &neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &JobTints {
            colors: tints,
            base: job * BLOCK_COUNT * 7,
        },
        id.y,
    );
    let fluid_neighborhood = FluidNeighborhood::new(halo, job * HALO_WORDS);
    shared_mesh::mesh_block_tinted(
        &fluid_neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &HaloFluidTint {
            cells: halo,
            base: job * HALO_WORDS,
        },
        id.y,
    );
}

/// Per-cell fluid colour stored in the halo's fourth word.
struct HaloFluidTint<'a> {
    cells: &'a [u32],
    base: usize,
}

impl shared_mesh::TintSource for HaloFluidTint<'_> {
    fn color(&self, block: usize, _tint: usize, _default: u32) -> u32 {
        self.cells[self.base + block * 4 + 3] & 0x00ff_ffff
    }
}

/// Basic LSD radix sort, histogram pass. Four bits per pass.
#[spirv(compute(threads(64)))]
pub fn radix_sort_count(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] counts: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] params: &[u32],
) {
    let count = params[0] as usize;
    let shift = params[1];
    let gid = id.x as usize;
    if gid >= count {
        return;
    }
    let digit = ((keys[gid] >> shift) & 0xF) as usize;
    unsafe {
        atomic_i_add::<
            u32,
            { shared_mesh::ATOMIC_SCOPE_DEVICE },
            { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
        >(&mut counts[digit], 1);
    }
}

/// Basic LSD radix sort, scatter pass. The host supplies the per-digit prefix
/// offsets after reading the histogram.
#[spirv(compute(threads(64)))]
pub fn radix_sort_scatter(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_keys: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] offsets: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
) {
    let count = params[0] as usize;
    let shift = params[1];
    let gid = id.x as usize;
    if gid >= count {
        return;
    }
    let key = keys[gid];
    let digit = ((key >> shift) & 0xF) as usize;
    let dst = unsafe {
        atomic_i_add::<
            u32,
            { shared_mesh::ATOMIC_SCOPE_DEVICE },
            { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
        >(&mut offsets[digit], 1)
    } as usize;
    out_keys[dst] = key;
    out_values[dst] = values[gid];
}

/// Copy visible translucent sections into contiguous vertex buffers and index
/// buffers, then remap each copied index into the shared compact vertex space
/// and emit one section position per compacted vertex.
#[spirv(compute(threads(64)))]
pub fn translucent_compact(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] copies: &[TranslucentCopy],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] source: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_section_positions: &mut [u32],
) {
    let section = id.x as usize / 64;
    let lane = id.x as usize % 64;
    if section >= copies.len() {
        return;
    }
    let copy = copies[section];
    let base_vertex = copy.dst_vertex_word_start / VERTEX_WORDS as u32;
    let mut i = lane;
    while i < copy.src_vertex_words as usize {
        let dst = copy.dst_vertex_word_start as usize + i;
        out_vertices[dst] = source[copy.src_vertex_word_start as usize + i];
        let vertex = dst / 4;
        let pos = vertex * 3;
        out_section_positions[pos] = copy.section_x as u32;
        out_section_positions[pos + 1] = copy.section_y as u32;
        out_section_positions[pos + 2] = copy.section_z as u32;
        i += 64;
    }
    let mut i = lane;
    while i < copy.src_index_count as usize {
        out_indices[copy.dst_index_start as usize + i] =
            source[copy.src_index_start as usize + i] + base_vertex;
        i += 64;
    }
}

/// Build one sort key per translucent face. The key is the squared distance
/// from the camera to the face centre; because radix sort is ascending and the
/// key is inverted, the farthest faces are emitted first (back-to-front).
#[spirv(compute(threads(64)))]
pub fn translucent_face_keys(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vertices: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] section_positions: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] indices: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] keys: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] values: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
) {
    let face = id.x as usize;
    let face_count = params[0] as usize;
    if face >= face_count {
        return;
    }
    // params[1..4] carry the camera position bit-cast as u32.
    let camera = [
        f32::from_bits(params[1]),
        f32::from_bits(params[2]),
        f32::from_bits(params[3]),
    ];
    // The first four indices of a quad are its four distinct corners. This is
    // expanded by hand: a loop variable indexing runtime-sized arrays hit a
    // codegen path that aborted on the fourth corner.
    let mut center = [0.0f32; 3];
    macro_rules! corner {
        ($slot:expr) => {{
            let vertex = indices[face * 6 + $slot] as usize;
            let base = vertex * VERTEX_WORDS as usize;
            let pos = vertex * 3;
            let word = vertices[base];
            center[0] += (word & 0xff) as f32 * 0.0625
                + section_positions[pos] as i32 as f32 * 16.0;
            center[1] += ((word >> 8) & 0xff) as f32 * 0.0625
                + section_positions[pos + 1] as i32 as f32 * 16.0;
            center[2] += ((word >> 16) & 0xff) as f32 * 0.0625
                + section_positions[pos + 2] as i32 as f32 * 16.0;
        }};
    }
    corner!(0);
    corner!(1);
    corner!(2);
    corner!(3);
    center[0] *= 0.25;
    center[1] *= 0.25;
    center[2] *= 0.25;
    let dx = center[0] - camera[0];
    let dy = center[1] - camera[1];
    let dz = center[2] - camera[2];
    let distance = (dx * dx + dy * dy + dz * dz) as u32;
    keys[face] = u32::MAX - distance;
    values[face] = face as u32;
}

/// Reorder the compacted index buffer using the sorted face IDs.
#[spirv(compute(threads(64)))]
pub fn translucent_apply_sorted(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] source_indices: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sorted_faces: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] params: &[u32],
) {
    let face = id.x as usize;
    let face_count = params[0] as usize;
    if face >= face_count {
        return;
    }
    let source_face = sorted_faces[face] as usize;
    let mut i = 0;
    while i < 6 {
        out_indices[face * 6 + i] = source_indices[source_face * 6 + i];
        i += 1;
    }
}

/// Exclusive prefix sum for the 16-bin radix histogram.
#[spirv(compute(threads(16)))]
pub fn radix_sort_prefix(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] counts: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] offsets: &mut [u32],
) {
    if id.x != 0 {
        return;
    }
    let mut running = 0u32;
    let mut i = 0;
    while i < 16 {
        offsets[i] = running;
        running += counts[i];
        i += 1;
    }
}

/// Per-section window into the batched tint table.
struct JobTints<'a> {
    colors: &'a [u32],
    base: usize,
}

impl shared_mesh::TintSource for JobTints<'_> {
    fn color(&self, block: usize, tint: usize, _default: u32) -> u32 {
        self.colors[self.base + block * 7 + tint]
    }
}
