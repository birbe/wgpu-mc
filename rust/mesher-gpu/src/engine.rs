//! Renderer kernels for batched section meshing.
//!
//! `engine_count` runs the traversal once per block/layer and only accumulates
//! face counts. `engine_mesh` replays the same traversal into the exact output
//! ranges reserved by the count pass.

use crate::shared_mesh::{
    mesh_block_tinted, mesh_fluid, DirectModels, FlatTint, FluidNeighborhood, GpuFluidVisual,
    HaloNeighborhood, LayerCounter, MeshSink, NeighborhoodView, TintSource, BLOCK_COUNT,
    HALO_WORDS, PARAMS_PER_JOB, RENDER_LAYER_COUNT,
};
use crate::sinks::{CountSink, LayerSink};
use crate::tints::{HaloFluidTint, JobTints};
use spirv_std::arch::atomic_i_add;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// Run the block and fluid traversals for one cell into the given sink.
///
/// Both renderer kernels use the same two passes; only the sink and the block
/// tint source differ, so keeping the sequence here avoids the count and
/// emission passes drifting apart.
#[allow(clippy::too_many_arguments)]
fn mesh_block_and_fluids<S, C, N, F>(
    neighborhood: &N,
    fluid_neighborhood: &F,
    table: &DirectModels,
    block: usize,
    sink: &mut S,
    tints: &C,
    layer: u32,
    halo: &[u32],
    halo_base: usize,
    fluid_visuals: &[GpuFluidVisual],
) where
    S: MeshSink,
    C: TintSource,
    N: NeighborhoodView,
    F: NeighborhoodView,
{
    mesh_block_tinted(neighborhood, table, block, sink, tints, layer);
    mesh_fluid(
        fluid_neighborhood,
        table,
        block,
        sink,
        &HaloFluidTint {
            cells: halo,
            base: halo_base,
        },
        layer,
        fluid_visuals,
    );
}

/// Renderer count pass: one invocation per block and render layer. Only the
/// small layer-counter buffers are read by the host; geometry stays on device.
#[spirv(compute(threads(64), entry_point_name = "engine_count"))]
pub fn engine_count(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] halo: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)]
    models: &[crate::shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)]
    faces: &[crate::shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] layer_counters: &mut [LayerCounter],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] fluid_visuals: &[GpuFluidVisual],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= RENDER_LAYER_COUNT as u32 {
        return;
    }
    // Each z index is one section in the batch; every section carries its own
    // one-block halo, so a whole batch shares one dispatch and readback.
    let job = id.z as usize;
    let neighborhood = HaloNeighborhood::new(halo, job * HALO_WORDS, 0xffff_ffff);
    let fluid_neighborhood = FluidNeighborhood::new(halo, job * HALO_WORDS);
    let table = DirectModels { models, faces };
    let mut sink = CountSink { faces: 0 };
    mesh_block_and_fluids(
        &neighborhood,
        &fluid_neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &FlatTint,
        id.y,
        halo,
        job * HALO_WORDS,
        fluid_visuals,
    );
    if sink.faces != 0 {
        let counter = &mut layer_counters[job * RENDER_LAYER_COUNT + id.y as usize];
        unsafe {
            atomic_i_add::<
                u32,
                { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut counter.face, sink.faces);
        }
    }
}

/// Renderer emission pass. Every layer owns a vertex and index buffer
/// descriptor and writes exact, count-pass-sized ranges into it.
#[spirv(compute(threads(64), entry_point_name = "engine_mesh"))]
pub fn engine_mesh(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] halo: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)]
    models: &[crate::shared_mesh::GpuModel],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)]
    faces: &[crate::shared_mesh::GpuFace],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] tints: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] vertices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] indices: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] layer_counters: &mut [LayerCounter],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] params: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] fluid_visuals: &[GpuFluidVisual],
) {
    if id.x >= BLOCK_COUNT as u32 || id.y >= RENDER_LAYER_COUNT as u32 {
        return;
    }
    let job = id.z as usize;
    let neighborhood = HaloNeighborhood::new(halo, job * HALO_WORDS, 0xffff_ffff);
    let fluid_neighborhood = FluidNeighborhood::new(halo, job * HALO_WORDS);
    let table = DirectModels { models, faces };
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
    mesh_block_and_fluids(
        &neighborhood,
        &fluid_neighborhood,
        &table,
        id.x as usize,
        &mut sink,
        &JobTints {
            colors: tints,
            base: job * BLOCK_COUNT * 7,
        },
        id.y,
        halo,
        job * HALO_WORDS,
        fluid_visuals,
    );
}
