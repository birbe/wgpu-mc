struct UV {
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    blend: f32,
    padding: f32
};

struct UVs {
    uvs: array<UV>
};

struct ChunkOffset {
    x: i32,
    z: i32
}


@group(0) @binding(0) var<uniform> mat4_model: mat4x4<f32>;
@group(0) @binding(1) var<uniform> mat4_view: mat4x4<f32>;
@group(0) @binding(2) var<uniform> mat4_persp: mat4x4<f32>;

@group(0) @binding(3) var t_texture: texture_2d_array<f32>;
@group(0) @binding(4) var t_sampler: sampler;
@group(0) @binding(5) var t_lightmap: texture_2d<f32>;
@group(0) @binding(6) var t_lightmap_sampler: sampler;

@group(1) @binding(0) var<storage> chunk_data: array<u32>;
// One section position per compacted vertex. The GPU sorter bakes these into a
// single draw, so there is no per-section immediate any more.
@group(1) @binding(1) var<storage> section_positions: array<u32>;

struct VertexResult {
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
    @interpolate(flat) @location(20) shade: f32
};


@vertex
fn vert(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) base_vertex: u32
) -> VertexResult {
//    var vert1_i = (vi >> 2) << 4;
//    var vert1_i = (vi << 2) & 0xfffffffc;
//    var vert1_i = ((vi >> 2u) << 2u)+base_vertex;

    var offset = vi & 3;
    var vert1_i = vi & ~3u;

    var id = ((vert1_i + offset) << 2u) + base_vertex;

    var vert1_base = ((vert1_i) << 2u) + base_vertex;

    var vert1_v3 = chunk_data[vert1_base + 2u];
    var vert2_v3 = chunk_data[vert1_base + 6u];
    var vert3_v3 = chunk_data[vert1_base + 10u];
    var vert4_v3 = chunk_data[vert1_base + 14u];

    var v1_light = (vert1_v3 >> 16u) & 0xffu;
    var v2_light = (vert2_v3 >> 16u) & 0xffu;
    var v3_light = (vert3_v3 >> 16u) & 0xffu;
    var v4_light = (vert4_v3 >> 16u) & 0xffu;

    var v1_lc = 0.066666666666667 * vec2(f32(v1_light & 15u), f32((v1_light >> 4u) & 15u));
    var v2_lc = 0.066666666666667 * vec2(f32(v2_light & 15u), f32((v2_light >> 4u) & 15u));
    var v3_lc = 0.066666666666667 * vec2(f32(v3_light & 15u), f32((v3_light >> 4u) & 15u));
    var v4_lc = 0.066666666666667 * vec2(f32(v4_light & 15u), f32((v4_light >> 4u) & 15u));
    var v1_ao = f32((vert1_v3 >> 24u) & 0xffu) * 0.333333;
    var v2_ao = f32((vert2_v3 >> 24u) & 0xffu) * 0.333333;
    var v3_ao = f32((vert3_v3 >> 24u) & 0xffu) * 0.333333;
    var v4_ao = f32((vert4_v3 >> 24u) & 0xffu) * 0.333333;

    var uv = array<vec2<f32>,4>(
            vec2(1.0,1.0),
            vec2(0.0,1.0),
            vec2(0.0,0.0),
            vec2(1.0,0.0));

    var light_uv = uv[vi & 3];

    var vr: VertexResult;
    vr.int = vi & 3;
    vr.lc1 = v1_lc;
    vr.lc2 = v2_lc;
    vr.lc3 = v3_lc;
    vr.lc4 = v4_lc;
    vr.ao1 = v1_ao;
    vr.ao2 = v2_ao;
    vr.ao3 = v3_ao;
    vr.ao4 = v4_ao;

    vr.light_uv = light_uv;

    var v1 = chunk_data[id];
    var v2 = chunk_data[id + 1u];
    var v3 = chunk_data[id + 2u];
    var v4 = chunk_data[id + 3u];

    var x: f32 = f32(v1 & 0xffu) * 0.0625;
    var y: f32 = f32((v1 >> 8u) & 0xffu) * 0.0625;
    var z: f32 = f32((v1 >> 16u) & 0xffu) * 0.0625;

    var flags: u32 = v1 >> 24u;
    // Face normal code packed at bits 3..5 of the top byte: 1/2 = +/-X,
    // 3/4 = +/-Y, 5/6 = +/-Z. Match vanilla's directional shading.
    var normal_code: u32 = (v1 >> 27u) & 7u;
    var shade: f32 = 1.0;
    if (normal_code == 4u) {
        shade = 0.5;
    } else if (normal_code == 1u || normal_code == 2u) {
        shade = 0.6;
    } else if (normal_code == 5u || normal_code == 6u) {
        shade = 0.8;
    }
    vr.shade = shade;
    var r: u32 = v4 & 0xff;
    var g: u32 = (v4 >> 8u) & 0xff;
    var b: u32 = (v4 >> 16u) & 0xff;

    vr.color = vec4(f32(r) * 0.003921568627451, f32(g) * 0.003921568627451, f32(b) * 0.003921568627451, 1.0);

    var sprite_layer_u: u32 = v3 & 0xffffu;
    var light_byte = (v3 >> 16u) & 0xffu;
    var ao: f32 = f32((v3 >> 24u) & 0xffu) * 0.33333;

    var u: f32 = f32(v2 & 0xffffu) * 0.015625;
    var v: f32 = f32((v2 >> 16u) & 0xffffu) * 0.015625;

    if((flags & 1u) == 1u) {
        x = 16.0;
    }

    if((flags & 2u) == 2u) {
        y = 16.0;
    }

    if((flags & 4u) == 4u) {
        z = 16.0;
    }
    var pos = vec3<f32>(x, y, z);

    var section_pos = vec3<i32>(
        i32(section_positions[vi * 3u]),
        i32(section_positions[vi * 3u + 1u]),
        i32(section_positions[vi * 3u + 2u]));
    var world_pos = pos + vec3<f32>(f32(section_pos.x) * 16.0, f32(section_pos.y) * 16.0, f32(section_pos.z) * 16.0);

    vr.pos = mat4_persp * mat4_view * mat4_model * vec4(world_pos, 1.0);
    vr.tex_coords = vec2<f32>(u, v);
    vr.tex_coords2 = vec2(0.0, 0.0);
    vr.sprite_layer = i32(sprite_layer_u);
    vr.world_pos = world_pos;
    vr.ao = ao;

    var light_coords = vec2<u32>(light_byte & 15u, (light_byte >> 4u) & 15u);
    // Minecraft's `sample_lightmap` samples texel centres: ((level + 0.5) / 16).
    // x = block light, y = sky light.
    vr.light_coords = (vec2<f32>(f32(light_coords.x), f32(light_coords.y)) + vec2<f32>(0.5, 0.5)) * 0.0625;

    vr.blend = 0.0;

    return vr;
}

fn minecraft_sample_lighting(uv: vec2<f32>) -> vec3<f32> {
    return mix(uv.x * vec3(0.32156, 0.32156, 0.5) * 0.5 + uv.y * 0.5, vec3(1.0, 1.0, 1.0), uv.y);
}

@fragment
fn frag(
    in: VertexResult
) -> @location(0) vec4<f32> {
//    var ao: f32 = (in.ao * 0.7) + 0.3;

    var lc = mix(mix(in.lc3, in.lc4, in.light_uv.x), mix(in.lc2, in.lc1, in.light_uv.x), in.light_uv.y);
    var ao = 0.6 + 0.4 * mix(mix(in.ao3, in.ao4, in.light_uv.x), mix(in.ao2, in.ao1, in.light_uv.x), in.light_uv.y);

    // Sample Minecraft's own lightmap with the interpolated block/sky coords.
    // This carries the time-of-day sky colour, ambient light, night vision,
    // darkness and the brightness slider.
    let lightmap = textureSample(t_lightmap, t_lightmap_sampler, in.light_coords).rgb;

    let col = in.color * vec4<f32>(lightmap, 1.0) * vec4(in.shade, in.shade, in.shade, 1.0) * vec4(ao, ao, ao, 1.0) * textureSampleBias(t_texture, t_sampler, in.tex_coords, in.sprite_layer, -0.5);

//    let light = textureSample(lightmap_texture, lightmap_sampler, vec2(max(in.light_coords.x, in.light_coords.y), 0.0));

    if(col.a == 0.0f){
        discard;
    }
    return col;
}
