// Terrain fragment shader for the Slang task/mesh path (demo).
//
// The mesh stage (engine `occlusion.slang`) emits:
//   @location(0) uv          sprite pixels (0..16 for vanilla sprites)
//   @location(1) light       packed 0..255 block/sky light (unused)
//   @location(2) ao          smooth light value (unused)
//   @location(3) sprite_layer texture-array layer
//   @location(4) tint        0x00RRGGBB face tint
//   @location(5) light_coords 16x16 lightmap UV (block, sky)
//   @location(6) packed_ao   four 2-bit corner AO values + 3-bit normal
//   @location(7) light_uv    per-corner AO interpolation UV
//
// Group 0 is the engine's mesh intrinsics. Group 1 is declared by
// res/wgpu_mc/graph_viewer.yaml: block array, block sampler, lightmap,
// lightmap sampler.

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @interpolate(flat) @location(3) sprite_layer1: u32,
    @interpolate(flat) @location(4) tint: u32,
    @location(5) light_coords: vec2<f32>,
    @interpolate(flat) @location(6) packed_ao: u32,
    @location(7) light_uv: vec2<f32>,
    @interpolate(flat) @location(8) sprite_layer2: u32,
    @interpolate(flat) @location(9) sprite_blend: f32,
    @interpolate(flat) @location(10) sprite_size: vec2<f32>,
    @interpolate(flat) @location(11) flow_angle: f32,
};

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

// Vanilla's directional face shade. The engine normal codes are
// 1=west, 2=east, 3=up, 4=down, 5=north, 6=south.
fn face_shade(code: u32) -> f32 {
    switch code {
        case 3u: { return 1.0; }   // up
        case 4u: { return 0.5; }   // down
        case 5u, 6u: { return 0.8; } // north / south
        case 1u, 2u: { return 0.6; } // east / west
        default: { return 1.0; }
    }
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
fn frag(in: VertexOut) -> @location(0) vec4<f32> {
    // The block array stores one 64px edge-extended sprite per layer.
    let uv = flow_uv(in.uv, in.sprite_size, in.flow_angle) * (1.0 / 64.0);
    let tex1 = textureSampleBias(t_texture, t_sampler, uv, i32(in.sprite_layer1), -0.5);
    let tex2 = textureSampleBias(t_texture, t_sampler, uv, i32(in.sprite_layer2), -0.5);
    let tex = mix(tex1, tex2, in.sprite_blend);
    if (tex.a < 0.1) {
        discard;
    }

    // The mesher byte-swaps the tint so the low byte is red.
    let tint = vec3<f32>(
        f32(in.tint & 0xffu),
        f32((in.tint >> 8u) & 0xffu),
        f32((in.tint >> 16u) & 0xffu),
    ) / 255.0;

    // Bilinear interpolation of the four 2-bit corner AO values, exactly like
    // vanilla's per-vertex AO when the quad is rendered.
    let a0 = f32(in.packed_ao & 3u) / 3.0;
    let a1 = f32((in.packed_ao >> 2u) & 3u) / 3.0;
    let a2 = f32((in.packed_ao >> 4u) & 3u) / 3.0;
    let a3 = f32((in.packed_ao >> 6u) & 3u) / 3.0;
    let w = clamp(in.light_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let ao = mix(
        mix(a2, a3, w.x),
        mix(a1, a0, w.x),
        w.y,
    );
    // Vanilla maps AO 0..3 to a gentle [0.5, 1.0] darkening.
    let ao_shade = 0.5 + 0.5 * ao;

    let normal_code = (in.packed_ao >> 8u) & 7u;
    let directional = face_shade(normal_code);

    // light_coords is already (nibble + 0.5) / 16 from the mesh stage. The
    // 16x16 lightmap is rebuilt on the CPU when the time-of-day changes.
    let light = textureSampleLevel(
        t_lightmap,
        t_lightmap_sampler,
        in.light_coords,
        0.0,
    ).rgb;

    // Block texture, biome/block tint, lightmap and face shading. No sky, fog
    // or translucent pass: this is a terrain shader playground.
    let color = tex.rgb * tint * light * ao_shade * directional;
    return vec4<f32>(color, tex.a);
}
