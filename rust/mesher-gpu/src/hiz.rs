//! Hi-Z depth-chain construction and occlusion culling.
//!
//! The chain is a 2D texture array with one mip level per layer, so each kernel
//! can use a single image binding even though wgpu/naga do not expose storage
//! image binding arrays.

use crate::shared_mesh;
use spirv_std::arch::atomic_i_add;
use spirv_std::glam::{IVec4, Mat4, UVec2, UVec3, Vec2, Vec4};
use spirv_std::{spirv, Image};

/// The Hi-Z chain, written by [`hiz_copy_depth`] and [`hiz_next_mip`] as a 2D
/// texture array with one mip level: layer `i` stores mip level `i`. This
/// gives each kernel a single flat image binding; the mip being generated is
/// a layer index (dynamically uniform, from the push constants), which
/// sidesteps wgpu/naga's lack of storage-image binding arrays.
type HizChainStorage = Image!(2D, format = r32f, sampled = false, arrayed = true);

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
#[spirv(compute(threads(64), entry_point_name = "occlusion_cull"))]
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
    let uv_min = Vec2::new(ndc_min[0] * 0.5 + 0.5, 0.5 - ndc_max[1] * 0.5);
    let uv_max = Vec2::new(ndc_max[0] * 0.5 + 0.5, 0.5 - ndc_min[1] * 0.5);
    let px_min = uv_min * screen;
    let px_max = uv_max * screen;
    if px_max.x < 0.0 || px_max.y < 0.0 || px_min.x > screen.x - 1.0 || px_min.y > screen.y - 1.0 {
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
#[spirv(compute(threads(64), entry_point_name = "hiz_copy_depth"))]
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
#[spirv(compute(threads(64), entry_point_name = "hiz_next_mip"))]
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
    let last_x = (size.x & 1) != 0 && size.x >= 2 && id.x == (size.x / 2) - 1 && x0 + 2 < size.x;
    let last_y = (size.y & 1) != 0 && size.y >= 2 && id.y == (size.y / 2) - 1 && y0 + 2 < size.y;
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
