// GPU section meshing prototype.
//
// Dispatch: (64, active_section_count, 3)
//   x = one 4x4x4 block tile inside a section (64 tiles)
//   y = index into active_sections
//   z = render layer (0 solid, 1 cutout, 2 transparent)
//
// Each workgroup stages its quads in workgroup memory, reserves one contiguous
// range in the global per-layer counter with a single atomicAdd, then copies the
// staged quads cooperatively. Per-face global atomics are deliberately avoided.

const SECTION_BLOCKS: u32 = 4096u;
const SLOT_WORDS: u32 = 5120u;
const QUAD_WORDS: u32 = 6u;
const MAX_QUADS_PER_WORKGROUP: u32 = 384u;

const FLAG_OPAQUE: u32 = 1u;
const FLAG_FULL_CUBE: u32 = 2u;
const LAYER_SHIFT: u32 = 3u;

struct SectionMeta {
    origin: vec4<i32>,
    revision: u32,
    slot: u32,
    flags: u32,
    layer_mask: u32,
    neighbor_slots: array<i32, 27>,
    padding: u32,
};

struct BlockEntry {
    flags: u32,
    sprite_layers: array<u32, 6>,
    tint: u32,
};

struct MeshParams {
    active_count: u32,
    section_capacity: u32,
    quad_capacity: u32,
    layer_count: u32,
};

struct QuadWords {
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    w4: u32,
    w5: u32,
};

@group(0) @binding(0) var<storage, read> sections: array<u32>;
@group(0) @binding(1) var<storage, read> metas: array<SectionMeta>;
@group(0) @binding(2) var<storage, read> block_table: array<BlockEntry>;
@group(0) @binding(3) var<storage, read> active_sections: array<u32>;
@group(0) @binding(4) var<uniform> params: MeshParams;
@group(0) @binding(5) var<storage, read_write> quads: array<u32>;
// count[0..3] are per-layer quad counters. The finalize pass reads and resets them.
@group(0) @binding(6) var<storage, read_write> layer_counters: array<atomic<u32>, 3>;

var<workgroup> local_count: atomic<u32>;
var<workgroup> local_quads: array<u32, MAX_QUADS_PER_WORKGROUP * QUAD_WORDS>;
var<workgroup> local_quad_total: u32;
var<workgroup> reserved_base: u32;

fn block_index(x: i32, y: i32, z: i32) -> u32 {
    return u32(x) + u32(z) * 16u + u32(y) * 256u;
}

fn read_block(slot: u32, x: i32, y: i32, z: i32) -> u32 {
    return sections[slot * SLOT_WORDS + block_index(x, y, z)];
}

fn read_light(slot: u32, x: i32, y: i32, z: i32) -> u32 {
    let index = block_index(x, y, z);
    let word = sections[slot * SLOT_WORDS + SECTION_BLOCKS + (index >> 2u)];
    return (word >> ((index & 3u) * 8u)) & 0xffu;
}

fn entry_flags(block_id: u32) -> u32 {
    if (block_id >= arrayLength(&block_table)) {
        return 0u;
    }
    return block_table[block_id].flags;
}

fn read_entry(block_id: u32) -> BlockEntry {
    if (block_id >= arrayLength(&block_table)) {
        return BlockEntry(0u, array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u), 0x00ffffffu);
    }
    return block_table[block_id];
}

fn neighbor_slot(slot: u32, dx: i32, dy: i32, dz: i32) -> i32 {
    let index = (dy + 1) * 9 + (dz + 1) * 3 + (dx + 1);
    return metas[slot].neighbor_slots[index];
}

// Resolve a section-local coordinate that may be one block outside the section.
// Returns (slot, local x, local y, local z); slot -1 means a missing neighbour.
// The meta is indexed directly instead of being copied into every helper call:
// SectionMeta is 144 bytes and passing it by value is measurable on real GPUs.
fn resolve(slot: u32, x: i32, y: i32, z: i32) -> vec4<i32> {
    var dx = 0;
    var dy = 0;
    var dz = 0;
    var lx = x;
    var ly = y;
    var lz = z;

    if (lx < 0) {
        dx = -1;
        lx = lx + 16;
    } else if (lx >= 16) {
        dx = 1;
        lx = lx - 16;
    }
    if (ly < 0) {
        dy = -1;
        ly = ly + 16;
    } else if (ly >= 16) {
        dy = 1;
        ly = ly - 16;
    }
    if (lz < 0) {
        dz = -1;
        lz = lz + 16;
    } else if (lz >= 16) {
        dz = 1;
        lz = lz - 16;
    }

    if (dx == 0 && dy == 0 && dz == 0) {
        return vec4<i32>(i32(slot), lx, ly, lz);
    }
    return vec4<i32>(neighbor_slot(slot, dx, dy, dz), lx, ly, lz);
}

fn sample_block(slot: u32, x: i32, y: i32, z: i32) -> u32 {
    let resolved = resolve(slot, x, y, z);
    if (resolved.x < 0) {
        return 0u;
    }
    return read_block(u32(resolved.x), resolved.y, resolved.z, resolved.w);
}

fn sample_light(slot: u32, x: i32, y: i32, z: i32) -> u32 {
    let resolved = resolve(slot, x, y, z);
    if (resolved.x < 0) {
        // Missing neighbour sections are air. The prototype treats that as full
        // sky light; the engine should feed the real world light instead.
        return 0xf0u;
    }
    return read_light(u32(resolved.x), resolved.y, resolved.z, resolved.w);
}

fn sample_flags(slot: u32, x: i32, y: i32, z: i32) -> u32 {
    return entry_flags(sample_block(slot, x, y, z));
}

fn direction_vector(direction: u32) -> vec3<i32> {
    switch direction {
        case 0u: { return vec3<i32>(-1, 0, 0); }
        case 1u: { return vec3<i32>(1, 0, 0); }
        case 2u: { return vec3<i32>(0, -1, 0); }
        case 3u: { return vec3<i32>(0, 1, 0); }
        case 4u: { return vec3<i32>(0, 0, -1); }
        default: { return vec3<i32>(0, 0, 1); }
    }
}

fn axis_unit(axis: u32) -> vec3<i32> {
    if (axis == 0u) {
        return vec3<i32>(1, 0, 0);
    }
    if (axis == 1u) {
        return vec3<i32>(0, 1, 0);
    }
    return vec3<i32>(0, 0, 1);
}

// The two varying axes for a face: (0/-X,+X) uses Y/Z, (1/-Y,+Y) uses X/Z,
// (2/-Z,+Z) uses X/Y.
fn tangent_axes(direction: u32) -> vec2<u32> {
    let axis = direction >> 1u;
    if (axis == 0u) {
        return vec2<u32>(1u, 2u);
    }
    if (axis == 1u) {
        return vec2<u32>(0u, 2u);
    }
    return vec2<u32>(0u, 1u);
}

fn push_quad(quad: QuadWords) {
    let index = atomicAdd(&local_count, 1u);
    if (index >= MAX_QUADS_PER_WORKGROUP) {
        return;
    }
    let base = index * QUAD_WORDS;
    local_quads[base + 0u] = quad.w0;
    local_quads[base + 1u] = quad.w1;
    local_quads[base + 2u] = quad.w2;
    local_quads[base + 3u] = quad.w3;
    local_quads[base + 4u] = quad.w4;
    local_quads[base + 5u] = quad.w5;
}

@compute @workgroup_size(4, 4, 4)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let section_index = workgroup_id.y;
    if (section_index >= params.active_count) {
        return;
    }
    let layer = workgroup_id.z;
    if (layer >= params.layer_count) {
        return;
    }
    let slot = active_sections[section_index];
    if (slot >= params.section_capacity) {
        return;
    }

    if ((metas[slot].flags & 1u) == 0u) {
        return;
    }
    if ((metas[slot].layer_mask & (1u << layer)) == 0u) {
        return;
    }

    let tile = workgroup_id.x;
    let tile_x = tile % 4u;
    let tile_z = (tile / 4u) % 4u;
    let tile_y = tile / 16u;
    let pos = vec3<i32>(
        i32(tile_x * 4u + local_id.x),
        i32(tile_y * 4u + local_id.y),
        i32(tile_z * 4u + local_id.z),
    );

    let block_id = sample_block(slot, pos.x, pos.y, pos.z);
    let entry = read_entry(block_id);

    // This is intentionally a per-thread predicate, not an early return: every
    // invocation in the workgroup must reach the barriers below.
    if ((entry.flags & FLAG_FULL_CUBE) != 0u
        && ((entry.flags >> LAYER_SHIFT) & 3u) == layer) {
        for (var direction = 0u; direction < 6u; direction = direction + 1u) {
            let dv = direction_vector(direction);
            let nx = pos.x + dv.x;
            let ny = pos.y + dv.y;
            let nz = pos.z + dv.z;

            if ((sample_flags(slot, nx, ny, nz) & FLAG_OPAQUE) != 0u) {
                continue;
            }

            let light = sample_light(slot, nx, ny, nz);
            let axes = tangent_axes(direction);
            let u_axis = axes.x;
            let v_axis = axes.y;
            let u_vec = axis_unit(u_axis);
            let v_vec = axis_unit(v_axis);

            var ao_bits = 0u;
            for (var corner = 0u; corner < 4u; corner = corner + 1u) {
                let sx = corner & 1u;
                let sy = (corner >> 1u) & 1u;
                let su = select(-1, 1, sx == 1u);
                let sv = select(-1, 1, sy == 1u);

                let side_u = sample_flags(
                    slot,
                    nx + u_vec.x * su,
                    ny + u_vec.y * su,
                    nz + u_vec.z * su,
                );
                let side_v = sample_flags(
                    slot,
                    nx + v_vec.x * sv,
                    ny + v_vec.y * sv,
                    nz + v_vec.z * sv,
                );
                let corner_block = sample_flags(
                    slot,
                    nx + u_vec.x * su + v_vec.x * sv,
                    ny + u_vec.y * su + v_vec.y * sv,
                    nz + u_vec.z * su + v_vec.z * sv,
                );

                var occlusion = 0u;
                if ((side_u & FLAG_OPAQUE) != 0u) {
                    occlusion = occlusion + 1u;
                }
                if ((side_v & FLAG_OPAQUE) != 0u) {
                    occlusion = occlusion + 1u;
                }
                if ((corner_block & FLAG_OPAQUE) != 0u) {
                    occlusion = occlusion + 1u;
                }
                let ao = 3u - occlusion;
                ao_bits = ao_bits | (ao << (corner * 2u));
            }

            let face_axis = direction >> 1u;
            let positive = (direction & 1u) == 1u;
            var minp = vec3<u32>(u32(pos.x), u32(pos.y), u32(pos.z));
            var maxp = minp + vec3<u32>(1u, 1u, 1u);
            if (face_axis == 0u) {
                let plane = u32(pos.x) + select(0u, 1u, positive);
                minp.x = plane;
                maxp.x = plane;
            } else if (face_axis == 1u) {
                let plane = u32(pos.y) + select(0u, 1u, positive);
                minp.y = plane;
                maxp.y = plane;
            } else {
                let plane = u32(pos.z) + select(0u, 1u, positive);
                minp.z = plane;
                maxp.z = plane;
            }

            let sprite = entry.sprite_layers[direction];
            let quad = QuadWords(
                minp.x | (minp.y << 8u) | (minp.z << 16u) | (direction << 24u),
                maxp.x | (maxp.y << 8u) | (maxp.z << 16u) | (layer << 24u),
                sprite | (light << 16u) | (ao_bits << 24u),
                (0u) | (0u << 8u) | (16u << 16u) | (16u << 24u),
                entry.tint,
                slot,
            );
            push_quad(quad);
        }
    }

    workgroupBarrier();

    if (all(local_id == vec3<u32>(0u))) {
        local_quad_total = min(atomicLoad(&local_count), MAX_QUADS_PER_WORKGROUP);
        reserved_base = atomicAdd(&layer_counters[layer], local_quad_total);
    }

    workgroupBarrier();

    let total_words = local_quad_total * QUAD_WORDS;
    let layer_base = layer * params.quad_capacity * QUAD_WORDS;
    let layer_end = layer_base + params.quad_capacity * QUAD_WORDS;
    let global_start = layer_base + reserved_base * QUAD_WORDS;
    let thread_index = local_id.x + local_id.y * 4u + local_id.z * 16u;

    for (var i = thread_index; i < total_words; i = i + 64u) {
        let destination = global_start + i;
        if (destination < layer_end) {
            quads[destination] = local_quads[i];
        }
    }
}
