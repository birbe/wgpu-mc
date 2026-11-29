// Render-side expansion of packed quads.
//
// One non-indexed indirect draw per layer emits six vertices per quad. The
// vertex_index already includes first_vertex, so quad_index = vertex_index / 6
// addresses the layer's arena directly. There is no vertex buffer and no index
// buffer.
//
// This shader is a smoke-test shader: it displays the packed normal/light/AO/UV
// data instead of sampling the block texture array. The sprite layer is carried
// through so a real terrain shader can sample the texture array later.

struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<storage, read> quads: array<u32>;
@group(0) @binding(1) var<storage, read> section_origins: array<vec4<i32>>;
@group(0) @binding(2) var<uniform> camera: Camera;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    // x = light (0..1), y = ambient occlusion (0..1)
    @location(1) light_ao: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tint: vec3<f32>,
    @location(4) sprite_layer: f32,
};

fn corner_of(vertex_in_quad: u32) -> vec2<u32> {
    switch vertex_in_quad {
        case 0u: { return vec2<u32>(0u, 0u); }
        case 1u: { return vec2<u32>(1u, 0u); }
        case 2u: { return vec2<u32>(1u, 1u); }
        case 3u: { return vec2<u32>(0u, 0u); }
        case 4u: { return vec2<u32>(1u, 1u); }
        default: { return vec2<u32>(0u, 1u); }
    }
}

fn get_component(value: vec3<u32>, axis: u32) -> u32 {
    if (axis == 0u) {
        return value.x;
    }
    if (axis == 1u) {
        return value.y;
    }
    return value.z;
}

fn set_component(value: vec3<u32>, axis: u32, component: u32) -> vec3<u32> {
    var result = value;
    if (axis == 0u) {
        result.x = component;
    } else if (axis == 1u) {
        result.y = component;
    } else {
        result.z = component;
    }
    return result;
}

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

fn direction_normal(direction: u32) -> vec3<f32> {
    switch direction {
        case 0u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, -1.0); }
        default: { return vec3<f32>(0.0, 0.0, 1.0); }
    }
}

@vertex
fn vert(@builtin(vertex_index) vertex_index: u32) -> VertexOut {
    let quad_index = vertex_index / 6u;
    let vertex_in_quad = vertex_index % 6u;
    let base = quad_index * 6u;

    let w0 = quads[base + 0u];
    let w1 = quads[base + 1u];
    let w2 = quads[base + 2u];
    let w3 = quads[base + 3u];
    let w4 = quads[base + 4u];
    let w5 = quads[base + 5u];

    let direction = (w0 >> 24u) & 0xffu;
    let minp = vec3<u32>(w0 & 0xffu, (w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu);
    let maxp = vec3<u32>(w1 & 0xffu, (w1 >> 8u) & 0xffu, (w1 >> 16u) & 0xffu);

    let corner = corner_of(vertex_in_quad);
    let sx = corner.x;
    let sy = corner.y;

    let axes = tangent_axes(direction);
    let u_axis = axes.x;
    let v_axis = axes.y;
    let u_component =
        select(get_component(minp, u_axis), get_component(maxp, u_axis), sx == 1u);
    let v_component =
        select(get_component(minp, v_axis), get_component(maxp, v_axis), sy == 1u);
    var local_position = set_component(minp, u_axis, u_component);
    local_position = set_component(local_position, v_axis, v_component);

    let origin = section_origins[w5].xyz;
    let origin_f = vec3<f32>(f32(origin.x), f32(origin.y), f32(origin.z));
    let world = origin_f * 16.0 + vec3<f32>(
        f32(local_position.x),
        f32(local_position.y),
        f32(local_position.z),
    );

    let uv0 = f32(w3 & 0xffu);
    let uv1 = f32((w3 >> 8u) & 0xffu);
    let uv2 = f32((w3 >> 16u) & 0xffu);
    let uv3 = f32((w3 >> 24u) & 0xffu);
    let uv = vec2<f32>(
        select(uv0, uv2, sx == 1u),
        select(uv1, uv3, sy == 1u),
    ) / 64.0;

    let light = (w2 >> 16u) & 0xffu;
    let sky = f32((light >> 4u) & 15u) / 15.0;
    let block = f32(light & 15u) / 15.0;
    let ao_bits = (w2 >> 24u) & 0xffu;
    let ao_index = sx + sy * 2u;
    let ao = f32((ao_bits >> (ao_index * 2u)) & 3u) / 3.0;

    let tint = w4;
    let sprite_layer = f32(w2 & 0xffffu);

    var result: VertexOut;
    result.position = camera.view_proj * vec4<f32>(world, 1.0);
    result.uv = uv;
    result.light_ao = vec2<f32>(max(sky, block), ao);
    result.normal = direction_normal(direction);
    result.tint = vec3<f32>(
        f32((tint >> 16u) & 0xffu),
        f32((tint >> 8u) & 0xffu),
        f32(tint & 0xffu),
    ) / 255.0;
    result.sprite_layer = sprite_layer;
    return result;
}

@fragment
fn frag(input: VertexOut) -> @location(0) vec4<f32> {
    let normal = normalize(input.normal);
    let shade = 0.55 + 0.45 * max(dot(normal, normalize(vec3<f32>(0.45, 1.0, 0.35))), 0.0);
    let light = mix(0.06, 1.0, input.light_ao.x);
    let ao = mix(0.55, 1.0, input.light_ao.y);

    // A cheap UV checker makes the packed local UVs and sprite layer visible in
    // the smoke test. A real terrain shader samples the texture array here.
    let checker = 0.92
        + 0.08 * f32((i32(floor(input.uv.x * 64.0)) + i32(floor(input.uv.y * 64.0))) & 1);
    let sprite_debug = 0.9 + 0.1 * fract(input.sprite_layer / 4.0);

    let color = input.tint * shade * light * ao * checker * sprite_debug;
    return vec4<f32>(color, 1.0);
}
