//! GPU kernels for the translucent terrain draw.
//!
//! Sections are compacted into one vertex/index pair, optionally keyed by
//! camera distance and reordered by the radix sort.

use crate::shared_mesh::{TranslucentCopy, VERTEX_WORDS};
use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// Copy visible translucent sections into contiguous vertex buffers and index
/// buffers, then remap each copied index into the shared compact vertex space
/// and emit one section position per compacted vertex.
#[spirv(compute(threads(64), entry_point_name = "translucent_compact"))]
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
#[spirv(compute(threads(64), entry_point_name = "translucent_face_keys"))]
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
            center[0] +=
                (word & 0xff) as f32 * 0.0625 + section_positions[pos] as i32 as f32 * 16.0;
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
#[spirv(compute(threads(64), entry_point_name = "translucent_apply_sorted"))]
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
