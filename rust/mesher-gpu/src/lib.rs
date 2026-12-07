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
use spirv_std::glam::{IVec4, Mat4, UVec2, UVec3, Vec2, Vec4};
use spirv_std::{spirv, Image};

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

/// The Hi-Z chain, written by [`hiz_copy_depth`] and [`hiz_next_mip`] as a 2D
/// texture array with one mip level: layer `i` stores mip level `i`. This
/// gives each kernel a single flat image binding; the mip being generated is
/// a layer index (dynamically uniform, from the push constants), which
/// sidesteps wgpu/naga's lack of storage-image binding arrays.
type HizChainStorage = Image!(2D, format=r32f, sampled=false, arrayed=true);

/// The same chain, sampled for texel fetches by [`occlusion_cull`]. Layer `i`
/// takes the place of mip level `i`.
type HizChain = Image!(2D, type=f32, components=1, sampled, arrayed=true);

/// Push constants shared by the culling dispatch.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HizParams {
    /// Camera-relative world -> clip transform. It must be the same reversed-Z
    /// matrix used to render the solid depth prepass.
    pub view_projection: Mat4,
    /// Size of mip 0 in texels.
    pub screen_size: UVec2,
    /// Number of mip levels in [`occlusion_cull`]'s `hiz` texture.
    pub mip_count: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<HizParams>() == 80);

#[inline]
fn plane_contains(plane: Vec4, min: [f32; 3], max: [f32; 3]) -> bool {
    let x = if plane.x >= 0.0 { max[0] } else { min[0] };
    let y = if plane.y >= 0.0 { max[1] } else { min[1] };
    let z = if plane.z >= 0.0 { max[2] } else { min[2] };
    plane.x * x + plane.y * y + plane.z * z + plane.w >= 0.0
}

/// Cull an AABB against the six clip planes derived from a column-major
/// world -> clip matrix. Positions are camera-section-relative.
#[inline]
fn aabb_in_frustum(mvp: Mat4, min: [f32; 3], max: [f32; 3]) -> bool {
    let r0 = mvp.row(0);
    let r1 = mvp.row(1);
    let r2 = mvp.row(2);
    let r3 = mvp.row(3);
    plane_contains(r3 + r0, min, max)
        && plane_contains(r3 - r0, min, max)
        && plane_contains(r3 + r1, min, max)
        && plane_contains(r3 - r1, min, max)
        && plane_contains(r2, min, max)
        && plane_contains(r3 - r2, min, max)
}

/// Test section AABBs against a Hi-Z chain and append every section that is
/// not conservatively occluded.
///
/// One invocation handles one candidate. A section is only rejected when the
/// nearest point of its box is still farther than the farthest solid surface
/// in *every* Hi-Z texel the box covers, so the test never removes geometry
/// that could be visible.
#[spirv(compute(threads(64)))]
pub fn occlusion_cull(
    #[spirv(global_invocation_id)] id: UVec3,
    // One section position per candidate; xyz are section coordinates in the
    // same space as `view_projection`, w is unused. i32 so negative sections
    // work without reinterpreting.
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] section_coords: &[IVec4],
    // The Hi-Z chain; layer i stores mip level i of the solid-only depth
    // prepass, layer 0 = full resolution.
    #[spirv(descriptor_set = 0, binding = 1)] hiz: &HizChain,
    // Indices into `section_coords` that survived the test.
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] sections_out: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] sections_out_counter: &mut u32,
    #[spirv(push_constant)] params: &HizParams,
) {
    let index = id.x as usize;
    if index >= section_coords.len() {
        return;
    }

    macro_rules! emit_visible {
        () => {{
            let slot = unsafe {
                atomic_i_add::<
                    u32,
                    { shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(sections_out_counter, 1)
            };
            if (slot as usize) < sections_out.len() {
                sections_out[slot as usize] = index as u32;
            }
            return;
        }};
    }

    if params.mip_count == 0 || params.screen_size.x == 0 || params.screen_size.y == 0 {
        emit_visible!();
    }

    let coord = section_coords[index];
    let base = [
        (coord.x * 16) as f32,
        (coord.y * 16) as f32,
        (coord.z * 16) as f32,
    ];
    let mvp = params.view_projection;

    // Frustum early-out: skip sections that cannot appear on screen at all.
    // The main draw still applies its CPU frustum test, but this keeps the
    // occlusion list (and the translucent records) bounded.
    let max = [base[0] + 16.0, base[1] + 16.0, base[2] + 16.0];
    if !aabb_in_frustum(mvp, base, max) {
        return;
    }

    // NDC bounds of the projected box. `ndc_min`/`ndc_max` are min/max over all
    // eight corners for x, y and z.
    let mut ndc_min = [f32::MAX; 3];
    let mut ndc_max = [f32::MIN; 3];
    let mut valid = true;
    macro_rules! project_corner {
        ($x:expr, $y:expr, $z:expr) => {{
            let clip = mvp * Vec4::new($x, $y, $z, 1.0);
            if clip.w > 1.0e-6 {
                let ndc = clip.truncate() / clip.w;
                ndc_min[0] = ndc_min[0].min(ndc.x);
                ndc_min[1] = ndc_min[1].min(ndc.y);
                ndc_min[2] = ndc_min[2].min(ndc.z);
                ndc_max[0] = ndc_max[0].max(ndc.x);
                ndc_max[1] = ndc_max[1].max(ndc.y);
                ndc_max[2] = ndc_max[2].max(ndc.z);
            } else {
                // The box crosses the eye plane, where perspective division is
                // meaningless. Be conservative and keep the section.
                valid = false;
            }
        }};
    }
    let x1 = base[0] + 16.0;
    let y1 = base[1] + 16.0;
    let z1 = base[2] + 16.0;
    project_corner!(base[0], base[1], base[2]);
    project_corner!(x1, base[1], base[2]);
    project_corner!(base[0], y1, base[2]);
    project_corner!(x1, y1, base[2]);
    project_corner!(base[0], base[1], z1);
    project_corner!(x1, base[1], z1);
    project_corner!(base[0], y1, z1);
    project_corner!(x1, y1, z1);
    if !valid {
        emit_visible!();
    }

    // Projected rect in pixels. NDC [-1, 1] maps to the full attachment, but
    // framebuffer Y grows downward while NDC Y grows upward, so the Y extents
    // swap when remapping. Getting this wrong makes the lower half of the
    // screen test against the upper half of the Hi-Z chain.
    let screen = Vec2::new(params.screen_size.x as f32, params.screen_size.y as f32);
    let uv_min = Vec2::new(
        ndc_min[0] * 0.5 + 0.5,
        0.5 - ndc_max[1] * 0.5,
    );
    let uv_max = Vec2::new(
        ndc_max[0] * 0.5 + 0.5,
        0.5 - ndc_min[1] * 0.5,
    );
    let px_min = uv_min * screen;
    let px_max = uv_max * screen;
    if px_max.x < 0.0
        || px_max.y < 0.0
        || px_min.x > screen.x - 1.0
        || px_min.y > screen.y - 1.0
    {
        // Off screen. Frustum culling is the caller's job; this pass only
        // decides occlusion, so keep the section.
        emit_visible!();
    }
    // Conservatively round the rect out and pad it: `lo` must be floored,
    // `hi` must be ceiled, otherwise an AABB touching the occluder's edge can
    // lose its last partially-covered pixel/tile and be culled one frame too
    // early.
    let last = screen - Vec2::splat(1.0);
    let pad = Vec2::splat(2.0);
    let lo = (px_min - pad).max(Vec2::ZERO).min(last).floor().as_uvec2();
    let hi = (px_max + pad).max(Vec2::ZERO).min(last).ceil().as_uvec2();
    let hi = UVec2::new(hi.x.max(lo.x), hi.y.max(lo.y));

    // Pick the mip at which the rect fits into a 2x2 texel footprint, matching
    // the usual Hi-Z rule: LOD = ceil(log2(max_extent / 2)). Rounding to a
    // coarser level is still conservative but loses culling effectiveness.
    let extent = (hi.x - lo.x).max(hi.y - lo.y) + 1;
    let half = (extent >> 1) + (extent & 1);
    let mut lod = 32 - (half - 1).leading_zeros();
    let last_mip = params.mip_count - 1;
    if lod > last_mip {
        lod = last_mip;
    }

    let mip_w = (params.screen_size.x >> lod).max(1);
    let mip_h = (params.screen_size.y >> lod).max(1);
    let tx0 = lo.x >> lod;
    let ty0 = lo.y >> lod;
    let tx1 = (hi.x >> lod).min(mip_w - 1);
    let ty1 = (hi.y >> lod).min(mip_h - 1);
    if tx1 > tx0 + 1 || ty1 > ty0 + 1 {
        // Not enough mip levels to cover the rect with one 2x2 read; do not
        // risk a false occlusion.
        emit_visible!();
    }
    let tx1 = (tx0 + 1).min(tx1);
    let ty1 = (ty0 + 1).min(ty1);

    // Every mip texel is a min over its tile, so the min over the covered
    // texels is the farthest solid depth anywhere in the rect. Reversed-Z:
    // the box's nearest point is its *largest* NDC z.
    let d00: f32 = hiz.fetch(UVec3::new(tx0, ty0, lod));
    let d10: f32 = hiz.fetch(UVec3::new(tx1, ty0, lod));
    let d01: f32 = hiz.fetch(UVec3::new(tx0, ty1, lod));
    let d11: f32 = hiz.fetch(UVec3::new(tx1, ty1, lod));
    let farthest_solid = d00.min(d10).min(d01).min(d11);
    if ndc_max[2] + 1.0e-5 < farthest_solid {
        // Even the nearest corner is behind the solid surface in every covered
        // texel, so the whole box is occluded. The epsilon avoids culling on
        // coplanar/silhouette depths.
        return;
    }
    emit_visible!();
}

/// The depth prepass, sampled as a plain depth image so level 0 of the Hi-Z
/// chain can be populated by a compute pass instead of a color target.
type DepthSource = Image!(2D, type=f32, components=1, sampled, depth);

/// Push constants for [`hiz_copy_depth`].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HizCopyParams {
    /// Size of the depth image in texels.
    pub size: UVec2,
    pub _pad: UVec2,
}

const _: () = assert!(core::mem::size_of::<HizCopyParams>() == 16);

/// Copy the depth prepass into layer 0 of the Hi-Z chain.
#[spirv(compute(threads(64)))]
pub fn hiz_copy_depth(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0)] depth: &DepthSource,
    #[spirv(descriptor_set = 0, binding = 1)] out: &HizChainStorage,
    #[spirv(push_constant)] params: &HizCopyParams,
) {
    if id.x >= params.size.x || id.y >= params.size.y {
        return;
    }
    let d: f32 = depth.fetch(UVec2::new(id.x, id.y));
    unsafe {
        out.write(UVec3::new(id.x, id.y, 0), d);
    }
}

/// Push constants for [`hiz_next_mip`].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HizMipParams {
    /// The mip being generated, as a chain layer index. Its source is layer
    /// `dst_mip - 1`. Must be at least 1; the dispatch is a no-op for 0.
    pub dst_mip: u32,
}

const _: () = assert!(core::mem::size_of::<HizMipParams>() == 4);

/// Build the next Hi-Z level by min-reducing a 2x2 footprint of the previous
/// level (reversed-Z: the chain stores the farthest depth per footprint, which
/// is what makes the occlusion test conservative).
///
/// The host binds the chain once as a single read-write storage view (2D
/// array, layer `i` = mip level `i`) and dispatches once per level with
/// `dst_mip` in the immediate data. The invocation reads layer `dst_mip - 1`
/// and writes layer `dst_mip`. The source mip's size is derived from the
/// texture's base size (`query_size`), so nothing else needs to be pushed per
/// dispatch. Odd source dimensions are handled by clamping the footprint, so
/// the last destination texel can cover a single source column/row.
#[spirv(compute(threads(64)))]
pub fn hiz_next_mip(
    #[spirv(global_invocation_id)] id: UVec3,
    // The full Hi-Z chain: layer i stores mip level i.
    #[spirv(descriptor_set = 0, binding = 0)] chain: &HizChainStorage,
    #[spirv(push_constant)] params: &HizMipParams,
) {
    if params.dst_mip == 0 {
        return;
    }
    let layer = params.dst_mip;

    // query_size on an arrayed image returns (width, height, layer count) of
    // the base level. Layer i's mip is max(1, base >> i), so the source mip
    // (layer - 1) is max(1, base >> (layer - 1)).
    let base = chain.query_size::<UVec3>();
    let shift = layer - 1;
    let size = UVec2::new((base.x >> shift).max(1), (base.y >> shift).max(1));

    let x0 = id.x * 2;
    let y0 = id.y * 2;
    if x0 >= size.x || y0 >= size.y {
        return;
    }
    let x1 = (x0 + 1).min(size.x - 1);
    let y1 = (y0 + 1).min(size.y - 1);

    let c00: f32 = chain.read(UVec3::new(x0, y0, layer - 1));
    let c10: f32 = chain.read(UVec3::new(x1, y0, layer - 1));
    let c01: f32 = chain.read(UVec3::new(x0, y1, layer - 1));
    let c11: f32 = chain.read(UVec3::new(x1, y1, layer - 1));

    // Reversed-Z: a tile may only cull geometry that is behind its FARTHEST
    // surface, so the chain min-reduces (larger depth = closer). A mip's size
    // is floor(source / 2), so when the source dimension is odd the leftover
    // column/row is not part of any normal 2x2 footprint. The last destination
    // texel must include it or the edge of the Hi-Z under-covers and sections
    // at the screen edge get culled incorrectly.
    let mut farthest = c00.min(c10).min(c01).min(c11);
    let last_x = (size.x & 1) != 0
        && size.x >= 2
        && id.x == (size.x / 2) - 1
        && x0 + 2 < size.x;
    let last_y = (size.y & 1) != 0
        && size.y >= 2
        && id.y == (size.y / 2) - 1
        && y0 + 2 < size.y;
    if last_x {
        let x2 = x0 + 2;
        let e0: f32 = chain.read(UVec3::new(x2, y0, layer - 1));
        let e1: f32 = chain.read(UVec3::new(x2, y1, layer - 1));
        farthest = farthest.min(e0).min(e1);
    }
    if last_y {
        let y2 = y0 + 2;
        let e0: f32 = chain.read(UVec3::new(x0, y2, layer - 1));
        let e1: f32 = chain.read(UVec3::new(x1, y2, layer - 1));
        farthest = farthest.min(e0).min(e1);
    }
    if last_x && last_y {
        let e: f32 = chain.read(UVec3::new(x0 + 2, y0 + 2, layer - 1));
        farthest = farthest.min(e);
    }
    unsafe {
        chain.write(UVec3::new(id.x, id.y, layer), farthest);
    }
}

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
        // `block` is the section-local index (0..4096), while the halo is an
        // 18^3 grid with a one-cell border. Map through the halo layout; using
        // the section index directly read another cell's tint, which made
        // water/ice alternate between tinted and untinted (white) patches.
        let dim = shared_mesh::HALO_DIM as usize;
        let x = block & 15;
        let z = (block >> 4) & 15;
        let y = (block >> 8) & 15;
        let halo = ((y + 1) * dim + z + 1) * dim + x + 1;
        self.cells[self.base + halo * 4 + 3] & 0x00ff_ffff
    }
}

/// Stable LSD radix sort, histogram pass. Four bits per pass.
///
/// Each workgroup counts its own 64-item tile into a private 16-bin row. The
/// scan is deterministic (one lane per bin, no atomics), which is what makes
/// the following scatter stable and keeps the translucent order from
/// flickering as workgroups are scheduled differently each frame.
#[spirv(compute(threads(64)))]
pub fn radix_sort_count(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hist: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] params: &[u32],
) {
    let count = params[0] as usize;
    let shift = params[1];
    let gid = id.x as usize;
    let group = gid / 64;
    let lane = gid % 64;
    if lane >= 16 {
        return;
    }
    let mut tally = 0u32;
    let mut i = 0usize;
    while i < 64 {
        let item = group * 64 + i;
        if item < count && ((keys[item] >> shift) & 0xF) as usize == lane {
            tally += 1;
        }
        i += 1;
    }
    hist[group * 16 + lane] = tally;
}

/// Stable LSD radix sort, scatter pass. `group_offsets` holds the exclusive
/// prefix of every tile histogram. A tile's items are written in lane order,
/// so faces with equal keys keep their previous relative order.
#[spirv(compute(threads(64)))]
pub fn radix_sort_scatter(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] keys: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out_keys: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_values: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] group_offsets: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] params: &[u32],
) {
    let count = params[0] as usize;
    let shift = params[1];
    let gid = id.x as usize;
    if gid >= count {
        return;
    }
    let group = gid / 64;
    let lane = gid % 64;
    let key = keys[gid];
    let digit = ((key >> shift) & 0xF) as usize;
    // Rank among earlier keys in this tile that share the digit.
    let mut rank = 0u32;
    let mut i = 0usize;
    while i < lane {
        let item = group * 64 + i;
        if item < count && ((keys[item] >> shift) & 0xF) as usize == digit {
            rank += 1;
        }
        i += 1;
    }
    let dst = (group_offsets[group * 16 + digit] + rank) as usize;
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

/// Exclusive prefix sum: first across the 16 bins, then across every tile in
/// bin order. Each tile's elements therefore land in a contiguous, globally
/// ordered range and equal keys stay in their previous order (stable LSD).
#[spirv(compute(threads(1)))]
pub fn radix_sort_prefix(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] hist: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] group_offsets: &mut [u32],
) {
    if id.x != 0 {
        return;
    }
    let groups = hist.len() / 16;
    let mut base = 0u32;
    let mut bin = 0usize;
    while bin < 16 {
        let mut running = base;
        let mut group = 0usize;
        while group < groups {
            group_offsets[group * 16 + bin] = running;
            running += hist[group * 16 + bin];
            group += 1;
        }
        base = running;
        bin += 1;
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
