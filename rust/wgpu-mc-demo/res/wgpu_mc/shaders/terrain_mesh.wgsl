// GPU-driven terrain. A compute pass culls section slots against the Hi-Z
// chain built from the previous frame's visible geometry, then the main pass
// draws the compact visible list with one indirect mesh-task dispatch per
// layer. The depth prepass redraws the previous frame's visible list with the
// current camera. Translucent sections draw in GPU-sorted section order and
// sort their quads back-to-front inside each mesh workgroup.
enable wgpu_mesh_shader;

const QUADS_PER_WORKGROUP: u32 = 32u;
const MAX_VERTICES: u32 = 128u;
const MAX_PRIMITIVES: u32 = 64u;

const LAYER_SOLID: u32 = 0u;
const LAYER_CUTOUT: u32 = 1u;
const LAYER_TRANSLUCENT: u32 = 2u;

struct SectionRecord {
    // Section coordinates in the chunk-section grid (Y is the section index).
    pos: vec3<i32>,
    // Bit 0..3: layer has geometry.
    flags: u32,
    // Word offset of each layer's dense 16-word quads in chunk_data.
    word_start: vec4<u32>,
    // Quad count per layer.
    quads: vec4<u32>,
}

struct Params {
    // Section-relative world -> clip matrix, matching the depth prepass.
    view_projection: mat4x4<f32>,
    // Camera position in world space (the translucent quad sort).
    camera_pos: vec3<f32>,
    _pad0: f32,
    camera_section: vec2<i32>,
    screen: vec2<f32>,
    mip_count: u32,
    translucent_count: u32,
    slot_count: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> mat4_model: mat4x4<f32>;
@group(0) @binding(1) var<uniform> mat4_view: mat4x4<f32>;
@group(0) @binding(2) var<uniform> mat4_persp: mat4x4<f32>;

@group(0) @binding(3) var t_texture: texture_2d_array<f32>;
@group(0) @binding(4) var t_sampler: sampler;
@group(0) @binding(5) var t_lightmap: texture_2d<f32>;
@group(0) @binding(6) var t_lightmap_sampler: sampler;

@group(1) @binding(0) var<storage> chunk_data: array<u32>;

@group(2) @binding(0) var<storage> records: array<SectionRecord>;
@group(2) @binding(1) var<uniform> params: Params;
// Compact section slots that survived the Hi-Z cull, in draw order.
@group(2) @binding(2) var<storage, read_write> visible_sections: array<u32>;
// Translucent section slots, GPU-sorted farthest first.
@group(2) @binding(3) var<storage> sorted_sections: array<u32>;
// R32Float Hi-Z min-chain, level 0 = full resolution (reversed-Z).
@group(2) @binding(4) var t_hiz: texture_2d<f32>;
@group(2) @binding(5) var<storage, read_write> visible_count: array<atomic<u32>>;
// [task_count, 1, 1] for `draw_mesh_tasks_indirect`.
@group(2) @binding(6) var<storage, read_write> draw_args: array<u32>;
// Compute-only sort state.
@group(2) @binding(7) var<storage, read_write> sort_keys: array<u32>;
@group(2) @binding(8) var<storage, read_write> sort_values: array<u32>;
// [translucent_count, camera.x, camera.y, camera.z] (camera bitcast to u32).
@group(2) @binding(9) var<storage> sort_params: array<u32>;

struct TaskPayload {
    // Word offset of the section's first quad in chunk_data.
    word_start: u32,
    // Quad count for this layer.
    quads: u32,
    // Section origin, camera-section-relative.
    section: vec3<i32>,
    _pad: i32,
}

var<task_payload> payload: TaskPayload;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) tex_coords: vec2<f32>,
    @location(1) tex_coords2: vec2<f32>,
    @location(2) blend: f32,
    @location(3) normal: vec3<f32>,
    @location(4) world_pos: vec3<f32>,
    @location(5) light_coords: vec2<f32>,
    @interpolate(flat) @location(6) section: u32,
    @location(7) ao: f32,
    @interpolate(flat) @location(8) lc1: vec2<f32>,
    @interpolate(flat) @location(9) lc2: vec2<f32>,
    @interpolate(flat) @location(10) lc3: vec2<f32>,
    @interpolate(flat) @location(11) lc4: vec2<f32>,
    @interpolate(flat) @location(12) ao1: f32,
    @interpolate(flat) @location(13) ao2: f32,
    @interpolate(flat) @location(14) ao3: f32,
    @interpolate(flat) @location(15) ao4: f32,
    @location(16) light_uv: vec2<f32>,
    @interpolate(flat) @location(17) int: u32,
    @interpolate(flat) @location(18) sprite_layer: i32,
    @location(19) color: vec4<f32>,
    @interpolate(flat) @location(20) shade: f32,
}

struct PrimitiveOut {
    @builtin(triangle_indices) indices: vec3<u32>,
}

struct MeshOutput {
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
    @builtin(vertices) vertices: array<VertexOut, MAX_VERTICES>,
    @builtin(primitives) primitives: array<PrimitiveOut, MAX_PRIMITIVES>,
}

var<workgroup> mesh_output: MeshOutput;

// Translucent per-workgroup sort state: inverted distance keys and quad ids.
var<workgroup> quad_keys: array<u32, QUADS_PER_WORKGROUP>;
var<workgroup> quad_ids: array<u32, QUADS_PER_WORKGROUP>;

fn layer_has_geometry(record: SectionRecord, layer: u32) -> bool {
    return ((record.flags >> layer) & 1u) == 1u;
}

fn section_base(record: SectionRecord) -> vec3<f32> {
    return vec3<f32>(
        f32(record.pos.x - params.camera_section.x) * 16.0,
        f32(record.pos.y) * 16.0,
        f32(record.pos.z - params.camera_section.y) * 16.0,
    );
}

// --- Hi-Z AABB test (reversed-Z) ------------------------------------------

fn plane_contains(plane: vec4<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let p = select(lo, hi, plane.xyz >= vec3<f32>(0.0));
    return dot(plane.xyz, p) + plane.w >= 0.0;
}

fn aabb_in_frustum(mvp: mat4x4<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let r0 = vec4<f32>(mvp[0][0], mvp[1][0], mvp[2][0], mvp[3][0]);
    let r1 = vec4<f32>(mvp[0][1], mvp[1][1], mvp[2][1], mvp[3][1]);
    let r2 = vec4<f32>(mvp[0][2], mvp[1][2], mvp[2][2], mvp[3][2]);
    let r3 = vec4<f32>(mvp[0][3], mvp[1][3], mvp[2][3], mvp[3][3]);
    return plane_contains(r3 + r0, lo, hi)
        && plane_contains(r3 - r0, lo, hi)
        && plane_contains(r3 + r1, lo, hi)
        && plane_contains(r3 - r1, lo, hi)
        && plane_contains(r2, lo, hi)
        && plane_contains(r3 - r2, lo, hi);
}

fn project_corner(
    mvp: mat4x4<f32>,
    p: vec3<f32>,
    ndc_min: ptr<function, vec3<f32>>,
    ndc_max: ptr<function, vec3<f32>>,
) -> bool {
    let clip = mvp * vec4<f32>(p, 1.0);
    if (clip.w <= 1.0e-6) {
        return false;
    }
    let ndc = clip.xyz / clip.w;
    *ndc_min = min(*ndc_min, ndc);
    *ndc_max = max(*ndc_max, ndc);
    return true;
}

fn section_occluded(record: SectionRecord) -> bool {
    if (params.mip_count == 0u || params.screen.x == 0.0 || params.screen.y == 0.0) {
        return false;
    }
    let lo = section_base(record);
    let hi = lo + vec3<f32>(16.0);
    if (!aabb_in_frustum(params.view_projection, lo, hi)) {
        return true;
    }

    var ndc_min = vec3<f32>(1.0e30);
    var ndc_max = vec3<f32>(-1.0e30);
    var valid = true;
    for (var x = 0u; x < 2u; x += 1u) {
        for (var y = 0u; y < 2u; y += 1u) {
            for (var z = 0u; z < 2u; z += 1u) {
                let corner = select(
                    lo,
                    hi,
                    vec3<f32>(f32(x), f32(y), f32(z)) > vec3<f32>(0.0),
                );
                if (!project_corner(params.view_projection, corner, &ndc_min, &ndc_max)) {
                    valid = false;
                }
            }
        }
    }
    if (!valid) {
        return false;
    }

    let last = params.screen - vec2<f32>(1.0);
    let pad = vec2<f32>(2.0);
    let px_min = vec2<f32>(ndc_min.x * 0.5 + 0.5, 0.5 - ndc_max.y * 0.5) * params.screen;
    let px_max = vec2<f32>(ndc_max.x * 0.5 + 0.5, 0.5 - ndc_min.y * 0.5) * params.screen;
    let lo_px = clamp(px_min - pad, vec2<f32>(0.0), last);
    let hi_px = clamp(px_max + pad, vec2<f32>(0.0), last);
    let lo_i = vec2<u32>(u32(floor(lo_px.x)), u32(floor(lo_px.y)));
    let hi_i = vec2<u32>(
        u32(ceil(max(hi_px.x, lo_px.x))),
        u32(ceil(max(hi_px.y, lo_px.y))),
    );

    let extent = max(hi_i.x - lo_i.x, hi_i.y - lo_i.y) + 1u;
    let half = (extent >> 1u) + (extent & 1u);
    var lod = 32u - firstLeadingBit(half - 1u);
    if (lod >= params.mip_count) {
        lod = params.mip_count - 1u;
    }

    let mip_w = max(u32(params.screen.x) >> lod, 1u);
    let mip_h = max(u32(params.screen.y) >> lod, 1u);
    let tx0 = min(lo_i.x >> lod, mip_w - 1u);
    let ty0 = min(lo_i.y >> lod, mip_h - 1u);
    let tx1 = min(hi_i.x >> lod, mip_w - 1u);
    let ty1 = min(hi_i.y >> lod, mip_h - 1u);
    if (tx1 > tx0 + 1u || ty1 > ty0 + 1u) {
        // The rect needs more than one 2x2 footprint; do not risk a false cull.
        return false;
    }
    let txb = min(tx0 + 1u, tx1);
    let tyb = min(ty0 + 1u, ty1);

    let d00 = textureLoad(t_hiz, vec2<i32>(i32(tx0), i32(ty0)), i32(lod)).x;
    let d10 = textureLoad(t_hiz, vec2<i32>(i32(txb), i32(ty0)), i32(lod)).x;
    let d01 = textureLoad(t_hiz, vec2<i32>(i32(tx0), i32(tyb)), i32(lod)).x;
    let d11 = textureLoad(t_hiz, vec2<i32>(i32(txb), i32(tyb)), i32(lod)).x;
    let farthest_solid = min(min(d00, d10), min(d01, d11));
    // Reversed-Z: the nearest point of the box is its largest NDC z.
    return ndc_max.z + 1.0e-5 < farthest_solid;
}

// --- Cull compute ---------------------------------------------------------

@compute
@workgroup_size(64)
fn cull_sections(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x;
    if (slot >= params.slot_count) {
        return;
    }
    let record = records[slot];
    if (record.flags == 0u || section_occluded(record)) {
        return;
    }
    let index = atomicAdd(&visible_count[0], 1u);
    if (index < arrayLength(&visible_sections)) {
        visible_sections[index] = slot;
    }
}

@compute
@workgroup_size(1)
fn finalize_args() {
    let count = atomicLoad(&visible_count[0]);
    draw_args[0] = count;
    draw_args[1] = 1u;
    draw_args[2] = 1u;
}

// --- Task shaders ---------------------------------------------------------

fn dispatch_size(quads: u32) -> vec3<u32> {
    return vec3<u32>((quads + QUADS_PER_WORKGROUP - 1u) / QUADS_PER_WORKGROUP, 1u, 1u);
}

fn payload_for_slot(slot: u32, layer: u32) -> vec3<u32> {
    if (slot >= arrayLength(&records)) {
        return vec3<u32>(0u);
    }
    let record = records[slot];
    if (!layer_has_geometry(record, layer)) {
        return vec3<u32>(0u);
    }
    payload.word_start = record.word_start[layer];
    payload.quads = record.quads[layer];
    payload.section = vec3<i32>(
        record.pos.x - params.camera_section.x,
        record.pos.y,
        record.pos.z - params.camera_section.y,
    );
    payload._pad = 0;
    return dispatch_size(payload.quads);
}

fn task_layer(id: vec3<u32>, layer: u32) -> vec3<u32> {
    if (id.x >= arrayLength(&visible_sections)) {
        return vec3<u32>(0u);
    }
    return payload_for_slot(visible_sections[id.x], layer);
}

@task
@payload(payload)
@workgroup_size(1)
fn task_solid(@builtin(workgroup_id) id: vec3<u32>) -> @builtin(mesh_task_size) vec3<u32> {
    return task_layer(id, LAYER_SOLID);
}

@task
@payload(payload)
@workgroup_size(1)
fn task_cutout(@builtin(workgroup_id) id: vec3<u32>) -> @builtin(mesh_task_size) vec3<u32> {
    return task_layer(id, LAYER_CUTOUT);
}

// Translucent: section order comes from the GPU sort (farthest first).
@task
@payload(payload)
@workgroup_size(1)
fn task_translucent(@builtin(workgroup_id) id: vec3<u32>) -> @builtin(mesh_task_size) vec3<u32> {
    if (id.x >= params.translucent_count) {
        return vec3<u32>(0u);
    }
    return payload_for_slot(sorted_sections[id.x], LAYER_TRANSLUCENT);
}

// --- Quad decode ----------------------------------------------------------

// Decode one vertex of a quad exactly like the legacy vertex shader.
fn decode_vertex(word_base: u32, corner: u32, section_pos: vec3<i32>) -> VertexOut {
    let v1 = chunk_data[word_base];
    let v2 = chunk_data[word_base + 1u];
    let v3 = chunk_data[word_base + 2u];
    let v4 = chunk_data[word_base + 3u];

    var vr: VertexOut;
    vr.int = corner;

    var x = f32(v1 & 0xffu) * 0.0625;
    var y = f32((v1 >> 8u) & 0xffu) * 0.0625;
    var z = f32((v1 >> 16u) & 0xffu) * 0.0625;
    let flags = v1 >> 24u;
    if ((flags & 1u) == 1u) { x = 16.0; }
    if ((flags & 2u) == 2u) { y = 16.0; }
    if ((flags & 4u) == 4u) { z = 16.0; }
    let pos = vec3<f32>(x, y, z);

    let normal_code = (v1 >> 27u) & 7u;
    var shade = 1.0;
    if (normal_code == 4u) {
        shade = 0.5;
    } else if (normal_code == 1u || normal_code == 2u) {
        shade = 0.6;
    } else if (normal_code == 5u || normal_code == 6u) {
        shade = 0.8;
    }

    let u = f32(v2 & 0xffffu) * 0.015625;
    let v = f32((v2 >> 16u) & 0xffffu) * 0.015625;
    let sprite_layer = v3 & 0xffffu;
    let light_byte = (v3 >> 16u) & 0xffu;
    let ao = f32((v3 >> 24u) & 0xffu) * 0.33333;
    let r = v4 & 0xffu;
    let g = (v4 >> 8u) & 0xffu;
    let b = (v4 >> 16u) & 0xffu;

    let world_pos = pos + vec3<f32>(
        f32(section_pos.x) * 16.0,
        f32(section_pos.y) * 16.0,
        f32(section_pos.z) * 16.0,
    );

    vr.pos = mat4_persp * mat4_view * mat4_model * vec4<f32>(world_pos, 1.0);
    vr.tex_coords = vec2<f32>(u, v);
    vr.tex_coords2 = vec2<f32>(0.0);
    vr.normal = vec3<f32>(0.0);
    vr.blend = 0.0;
    vr.sprite_layer = i32(sprite_layer);
    vr.world_pos = world_pos;
    vr.ao = ao;
    vr.color = vec4<f32>(
        f32(r) * 0.003921568627451,
        f32(g) * 0.003921568627451,
        f32(b) * 0.003921568627451,
        1.0,
    );
    let uv = array<vec2<f32>, 4>(
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
    );
    vr.light_uv = uv[corner];
    vr.light_coords = vec2<f32>(
        f32(light_byte & 15u),
        f32((light_byte >> 4u) & 15u),
    ) * 0.0625 + vec2<f32>(0.03125);
    vr.shade = shade;
    vr.section = u32(section_pos.x);

    // The fragment stage interpolates the quad's four corner light/AO values
    // by `light_uv`; those live on the quad's four vertex records.
    let v1_light = (chunk_data[word_base + 2u] >> 16u) & 0xffu;
    let v2_light = (chunk_data[word_base + 6u] >> 16u) & 0xffu;
    let v3_light = (chunk_data[word_base + 10u] >> 16u) & 0xffu;
    let v4_light = (chunk_data[word_base + 14u] >> 16u) & 0xffu;
    vr.lc1 = vec2<f32>(f32(v1_light & 15u), f32((v1_light >> 4u) & 15u)) * 0.066666666666667;
    vr.lc2 = vec2<f32>(f32(v2_light & 15u), f32((v2_light >> 4u) & 15u)) * 0.066666666666667;
    vr.lc3 = vec2<f32>(f32(v3_light & 15u), f32((v3_light >> 4u) & 15u)) * 0.066666666666667;
    vr.lc4 = vec2<f32>(f32(v4_light & 15u), f32((v4_light >> 4u) & 15u)) * 0.066666666666667;
    vr.ao1 = f32((chunk_data[word_base + 2u] >> 24u) & 0xffu) * 0.333333;
    vr.ao2 = f32((chunk_data[word_base + 6u] >> 24u) & 0xffu) * 0.333333;
    vr.ao3 = f32((chunk_data[word_base + 10u] >> 24u) & 0xffu) * 0.333333;
    vr.ao4 = f32((chunk_data[word_base + 14u] >> 24u) & 0xffu) * 0.333333;

    return vr;
}

fn quad_center(word_base: u32, section_pos: vec3<i32>) -> vec3<f32> {
    var center = vec3<f32>(0.0);
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let v1 = chunk_data[word_base + corner * 4u];
        center += vec3<f32>(
            f32(v1 & 0xffu) * 0.0625,
            f32((v1 >> 8u) & 0xffu) * 0.0625,
            f32((v1 >> 16u) & 0xffu) * 0.0625,
        );
    }
    return center * 0.25 + vec3<f32>(
        f32(section_pos.x) * 16.0,
        f32(section_pos.y) * 16.0,
        f32(section_pos.z) * 16.0,
    );
}

// Inverted, saturated distance: larger distance = smaller key, so an ascending
// sort emits farthest quads first.
fn quad_key(word_base: u32, section_pos: vec3<i32>) -> u32 {
    let d = quad_center(word_base, section_pos) - params.camera_pos;
    let dist = u32(dot(d, d));
    return 0xffffu - min(dist, 0xffffu);
}

fn set_counts(local_index: u32, quads_in_workgroup: u32) {
    if (local_index == 0u) {
        mesh_output.vertex_count = quads_in_workgroup * 4u;
        mesh_output.primitive_count = quads_in_workgroup * 2u;
    }
}

fn emit_quad(local_index: u32, quad_word_base: u32, section_pos: vec3<i32>) {
    let vertex_base = local_index * 4u;
    for (var corner = 0u; corner < 4u; corner += 1u) {
        mesh_output.vertices[vertex_base + corner] =
            decode_vertex(quad_word_base + corner * 4u, corner, section_pos);
    }
    // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
    mesh_output.primitives[local_index * 2u].indices =
        vec3<u32>(vertex_base + 1u, vertex_base + 3u, vertex_base + 0u);
    mesh_output.primitives[local_index * 2u + 1u].indices =
        vec3<u32>(vertex_base + 2u, vertex_base + 3u, vertex_base + 1u);
}

// Bitonic network over 32 entries. `local_index` in 0..16 drives one
// compare-exchange pair per step.
fn bitonic_sort_quads(local_index: u32) {
    for (var k = 2u; k <= QUADS_PER_WORKGROUP; k <<= 1u) {
        for (var j = k >> 1u; j > 0u; j >>= 1u) {
            if (local_index < QUADS_PER_WORKGROUP / 2u) {
                let i = local_index * 2u;
                let partner = i ^ j;
                if (partner > i) {
                    let ascending = (i & k) == 0u;
                    let a = quad_keys[i];
                    let b = quad_keys[partner];
                    let should_swap = select(a > b, a < b, ascending);
                    if (should_swap) {
                        quad_keys[i] = b;
                        quad_keys[partner] = a;
                        let ia = quad_ids[i];
                        quad_ids[i] = quad_ids[partner];
                        quad_ids[partner] = ia;
                    }
                }
            }
            workgroupBarrier();
        }
    }
}

@mesh(mesh_output)
@payload(payload)
@workgroup_size(32)
fn mesh_entry(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let first_quad = wg.x * QUADS_PER_WORKGROUP;
    let quads = min(QUADS_PER_WORKGROUP, payload.quads - first_quad);
    set_counts(local_index, quads);
    if (local_index >= quads) {
        return;
    }
    let quad_word_base = payload.word_start + (first_quad + local_index) * 16u;
    emit_quad(local_index, quad_word_base, payload.section);
}

@mesh(mesh_output)
@payload(payload)
@workgroup_size(32)
fn mesh_entry_translucent(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let first_quad = wg.x * QUADS_PER_WORKGROUP;
    let quads = min(QUADS_PER_WORKGROUP, payload.quads - first_quad);
    set_counts(local_index, quads);

    // Fill the whole network; unused lanes sort to the end with key 0xffffffff.
    quad_keys[local_index] = 0xffffffffu;
    quad_ids[local_index] = local_index;
    workgroupBarrier();
    if (local_index < quads) {
        let quad_word_base = payload.word_start + (first_quad + local_index) * 16u;
        quad_keys[local_index] = quad_key(quad_word_base, payload.section);
    }
    workgroupBarrier();
    bitonic_sort_quads(local_index);
    workgroupBarrier();

    if (local_index >= quads) {
        return;
    }
    let quad = quad_ids[local_index];
    let quad_word_base = payload.word_start + (first_quad + quad) * 16u;
    emit_quad(local_index, quad_word_base, payload.section);
}

@fragment
fn frag(in: VertexOut) -> @location(0) vec4<f32> {
    let ao = 0.6 + 0.4 * mix(
        mix(in.ao3, in.ao4, in.light_uv.x),
        mix(in.ao2, in.ao1, in.light_uv.x),
        in.light_uv.y,
    );
    let lightmap = textureSample(t_lightmap, t_lightmap_sampler, in.light_coords).rgb;
    let col = in.color
        * vec4<f32>(lightmap, 1.0)
        * vec4<f32>(in.shade, in.shade, in.shade, 1.0)
        * vec4<f32>(ao, ao, ao, 1.0)
        * textureSampleBias(t_texture, t_sampler, in.tex_coords, in.sprite_layer, -0.5);
    if (col.a == 0.0) {
        discard;
    }
    return col;
}

// --- Translucent section keys (compute) -----------------------------------

@compute
@workgroup_size(64)
fn section_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = sort_params[0];
    if (id.x >= count) {
        return;
    }
    let slot = sorted_sections[id.x];
    let record = records[slot];
    let camera = vec3<f32>(
        bitcast<f32>(sort_params[1]),
        bitcast<f32>(sort_params[2]),
        bitcast<f32>(sort_params[3]),
    );
    let center = vec3<f32>(
        f32(record.pos.x) * 16.0 + 8.0,
        f32(record.pos.y) * 16.0 + 8.0,
        f32(record.pos.z) * 16.0 + 8.0,
    );
    let d = center - camera;
    let dist = u32(dot(d, d));
    // Inverted, saturated distance: ascending sort = farthest section first.
    sort_keys[id.x] = 0xffffu - min(dist, 0xffffu);
    sort_values[id.x] = slot;
}
