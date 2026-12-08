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
@group(0) @binding(7) var t_texture1: texture_2d_array<f32>;

fn sample_sprite(uv: vec2<f32>, index: u32, bias: f32) -> vec4<f32> {
    let slot = index & 3u;
    let layer = (index >> 2u) & 0x7ffu;
    let page = index >> 13u;
    let offset = vec2<f32>(f32(slot & 1u), f32(slot >> 1u)) * 64.0;
    let atlas_uv = (uv + offset) * (1.0 / 128.0);
    if (page == 1u) {
        return textureSampleBias(t_texture1, t_sampler, atlas_uv, i32(layer), bias);
    }
    return textureSampleBias(t_texture, t_sampler, atlas_uv, i32(layer), bias);
}

@group(1) @binding(0) var<storage> chunk_data: array<u32>;
// One section position per compacted vertex. The GPU sorter bakes these into a
// single draw, so there is no per-section immediate any more.
@group(1) @binding(1) var<storage> section_positions: array<u32>;

struct AnimationEntry {
    timeline_offset: u32,
    cycle_ticks: u32,
    flags: u32,
    width: u32,
    height: u32,
    pad: u32,
};

struct AnimationTick {
    layer1: u32,
    layer2: u32,
    frame_start: u32,
    frame_duration: u32,
};

struct AnimationTime {
    value: vec4<f32>,
};

@group(1) @binding(2) var<storage> animation_entries: array<AnimationEntry>;
@group(1) @binding(3) var<storage> animation_ticks: array<AnimationTick>;
@group(1) @binding(4) var<uniform> animation_time: AnimationTime;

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
    @interpolate(flat) @location(12) ao1: f32,
    @interpolate(flat) @location(13) ao2: f32,
    @interpolate(flat) @location(14) ao3: f32,
    @interpolate(flat) @location(15) ao4: f32,
    @location(16) light_uv: vec2<f32>,
    @interpolate(flat) @location(17) int: u32,
    @interpolate(flat) @location(18) sprite_layer: i32,
    @location(19) color: vec4<f32>,
    @interpolate(flat) @location(20) shade: f32,
    @interpolate(flat) @location(21) sprite_layer2: i32,
    @interpolate(flat) @location(22) sprite_blend: f32,
    @interpolate(flat) @location(23) sprite_size: vec2<f32>,
    @interpolate(flat) @location(24) flow_angle: f32,
};

struct ResolvedAnimation {
    layer1: u32,
    layer2: u32,
    blend: f32,
};

fn resolve_animation(base_layer: u32) -> ResolvedAnimation {
    var result = ResolvedAnimation(base_layer, base_layer, 0.0);
    let entry = animation_entries[base_layer];
    if (entry.cycle_ticks == 0u) {
        return result;
    }

    let cycle = f32(entry.cycle_ticks);
    var time = animation_time.value.x;
    time = time - floor(time / cycle) * cycle;
    if (time < 0.0) {
        time = time + cycle;
    }
    let tick_index = u32(floor(time));
    let tick = animation_ticks[entry.timeline_offset + tick_index];
    result.layer1 = tick.layer1;
    result.layer2 = tick.layer2;
    if ((entry.flags & 1u) != 0u && tick.frame_duration != 0u) {
        result.blend = clamp(
            (time - f32(tick.frame_start)) / f32(tick.frame_duration),
            0.0,
            1.0,
        );
    } else {
        result.layer2 = result.layer1;
    }
    return result;
}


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
    var animation = resolve_animation(sprite_layer_u);
    let animation_entry = animation_entries[sprite_layer_u];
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
    // Detail faces rounded onto a block boundary: nudge depth toward the
    // camera so they do not z-fight the full block face underneath.
    if ((v1 & 0x40000000u) != 0u) {
        vr.pos.z *= 1.00001;
    }
    vr.tex_coords = vec2<f32>(u, v);
    vr.tex_coords2 = vec2(0.0, 0.0);
    vr.sprite_layer = i32(animation.layer1);
    vr.sprite_layer2 = i32(animation.layer2);
    vr.sprite_blend = animation.blend;
    vr.sprite_size = vec2<f32>(f32(animation_entry.width), f32(animation_entry.height));
    vr.flow_angle = f32((v4 >> 24u) & 0xffu);
    vr.world_pos = world_pos;
    vr.ao = ao;

    var light_coords = vec2<u32>(light_byte & 15u, (light_byte >> 4u) & 15u);
    // Minecraft's `sample_lightmap` samples texel centres: ((level + 0.5) / 16).
    // x = block light, y = sky light.
    vr.light_coords = (vec2<f32>(f32(light_coords.x), f32(light_coords.y)) + vec2<f32>(0.5, 0.5)) * 0.0625;

    vr.blend = 0.0;

    return vr;
}

fn flow_uv(uv: vec2<f32>, size: vec2<f32>, angle_byte: f32) -> vec2<f32> {
    if (angle_byte >= 255.0 || size.x <= 0.0 || size.y <= 0.0) {
        return uv;
    }
    // Match FluidRenderer: atan2(flow.z, flow.x) - PI/2.
    let angle = angle_byte * (6.28318530718 / 255.0) - 1.57079632679;
    let c = cos(angle);
    let s = sin(angle);
    let p = uv - size * 0.5;
    let r = vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c) + size * 0.5;
    return fract(r / size) * size;
}

@fragment
fn frag(
    in: VertexResult
) -> @location(0) vec4<f32> {
    // Minecraft-style corner AO. The packed AO values are 0..3 (3 = open),
    // matching the 0.4..1.0 curve used by the opaque/cutout terrain shader.
    var ao = mix(
        mix(in.ao3, in.ao4, in.light_uv.x),
        mix(in.ao2, in.ao1, in.light_uv.x),
        in.light_uv.y,
    );
    ao = 0.4 + 0.6 * ao;

    // The lightmap is sampled per vertex and interpolated through
    // `in.light_coords`, exactly like the main terrain shader. It is raw
    // UNORM data, so it is used without an sRGB conversion.
    let lightmap = textureSample(t_lightmap, t_lightmap_sampler, in.light_coords).rgb;

    let uv = flow_uv(in.tex_coords * 64.0, in.sprite_size, in.flow_angle);
    let tex1 = sample_sprite(uv, u32(in.sprite_layer), -0.5);
    let tex2 = sample_sprite(uv, u32(in.sprite_layer2), -0.5);
    let tex = mix(tex1, tex2, in.sprite_blend);
    if (tex.a < 0.05) {
        discard;
    }

    let col = in.color
        * vec4<f32>(lightmap, 1.0)
        * vec4<f32>(in.shade, in.shade, in.shade, 1.0)
        * vec4<f32>(ao, ao, ao, 1.0)
        * tex;

    if (col.a == 0.0) {
        discard;
    }
    return col;
}
