//! Stable LSD radix sort used to order translucent faces back-to-front.

use spirv_std::glam::UVec3;
use spirv_std::spirv;

/// Stable LSD radix sort, histogram pass. Four bits per pass.
///
/// Each workgroup counts its own 64-item tile into a private 16-bin row. The
/// scan is deterministic (one lane per bin, no atomics), which is what makes
/// the following scatter stable and keeps the translucent order from
/// flickering as workgroups are scheduled differently each frame.
#[spirv(compute(threads(64), entry_point_name = "radix_sort_count"))]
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
#[spirv(compute(threads(64), entry_point_name = "radix_sort_scatter"))]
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

/// Exclusive prefix sum: first across the 16 bins, then across every tile in
/// bin order. Each tile's elements therefore land in a contiguous, globally
/// ordered range and equal keys stay in their previous order (stable LSD).
#[spirv(compute(threads(1), entry_point_name = "radix_sort_prefix"))]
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
