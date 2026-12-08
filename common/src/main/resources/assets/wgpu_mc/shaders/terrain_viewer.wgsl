// Fragment shader for the Slang mesh path, modelled on Minecraft's terrain
// shader: per-corner AO, directional face shade, the live 16x16 lightmap,
// sprite tint and the block texture array.
//
// Bind group 0 is reserved for the engine's @bg_mesh_intrinsics (task/mesh
// inputs and Hi-Z chain). Fragment bind groups are declared by the pipeline in
// graph.yaml, starting at group 1.

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,                         // sprite pixels
    @interpolate(flat) @location(3) sprite_layer1: u32,
    @interpolate(flat) @location(4) tint: u32,
    @location(5) light_coords: vec2<f32>,               // Minecraft lightmap UV
    // Bits 0..7: four 2-bit AO corners. Bits 8..10: face normal code.
    @interpolate(flat) @location(6) packed_ao: u32,
    @location(7) light_uv: vec2<f32>,                   // quad corner UV
    @interpolate(flat) @location(8) sprite_layer2: u32,
    @interpolate(flat) @location(9) sprite_blend: f32,
    @interpolate(flat) @location(10) sprite_size: vec2<f32>,
    @interpolate(flat) @location(11) flow_angle: f32,
};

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

@group(1) @binding(0) var t_texture: texture_2d_array<f32>;
@group(1) @binding(1) var t_sampler: sampler;
@group(1) @binding(2) var t_lightmap: texture_2d<f32>;
@group(1) @binding(3) var t_lightmap_sampler: sampler;
@group(1) @binding(4) var t_texture1: texture_2d_array<f32>;

// Sprites are packed four per 128x128 array layer. Each index selects a
// page (bit 13), a layer (bits 2..12) and a 64x64 slot (bits 0..1).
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

fn ao_corner(value: u32) -> f32 {
    // Vanilla averages four corner cells whose shade brightness is 0.2 for a
    // full solid block and 1.0 for open air:
    //     brightness = (4 - 0.8 * occluders) / 4 = 1.0 - 0.2 * occluders
    // `value` is 3 - occluders, hence 0.4 + 0.6 * (value / 3).
    return 0.4 + 0.6 * (f32(value) / 3.0);
}

fn face_shade(normal_code: u32) -> f32 {
    // Match vanilla's directional shading.
    if (normal_code == 4u) {
        return 0.5;
    }
    if (normal_code == 1u || normal_code == 2u) {
        return 0.6;
    }
    if (normal_code == 5u || normal_code == 6u) {
        return 0.8;
    }
    return 1.0;
}

@fragment
fn frag(in: VertexOut) -> @location(0) vec4<f32> {
    let uv = flow_uv(in.uv, in.sprite_size, in.flow_angle);
    let tex1 = sample_sprite(uv, in.sprite_layer1, -0.5);
    let tex2 = sample_sprite(uv, in.sprite_layer2, -0.5);
    let tex = mix(tex1, tex2, in.sprite_blend);
    if (tex.a < 0.05) {
        discard;
    }

    // Minecraft-style corner AO, interpolated across the quad.
    let ao0 = ao_corner(in.packed_ao & 3u);
    let ao1 = ao_corner((in.packed_ao >> 2u) & 3u);
    let ao2 = ao_corner((in.packed_ao >> 4u) & 3u);
    let ao3 = ao_corner((in.packed_ao >> 6u) & 3u);
    let ao = mix(
        mix(ao2, ao3, in.light_uv.x),
        mix(ao1, ao0, in.light_uv.x),
        in.light_uv.y,
    );

    let shade = face_shade((in.packed_ao >> 8u) & 7u);

    // Minecraft's lightmap and main render target are both RGBA8_UNORM, and
    // vanilla's terrain/particle shaders multiply texture * colour * lightmap
    // without any sRGB conversion. Keep the whole terrain path in that same
    // display space; encoding here would lift shadows by several times.
    let lightmap = textureSample(t_lightmap, t_lightmap_sampler, in.light_coords).rgb;

    // The mesher byte-swaps the tint so the low byte is red.
    let tint = vec3<f32>(
        f32(in.tint & 0xffu),
        f32((in.tint >> 8u) & 0xffu),
        f32((in.tint >> 16u) & 0xffu),
    ) / 255.0;

    let col = vec4<f32>(tint, 1.0)
        * vec4<f32>(lightmap, 1.0)
        * vec4<f32>(shade, shade, shade, 1.0)
        * vec4<f32>(ao, ao, ao, 1.0)
        * tex;

    if (col.a == 0.0) {
        discard;
    }
    return col;
}
