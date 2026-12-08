// Depth-only cutout prepass. The mesh stage emits solid and cutout quads;
// cutout fragments are alpha-tested here before they are allowed to write
// depth for the Hi-Z chain.

struct VertexOut {
    @location(0) uv: vec2<f32>,
    @interpolate(flat) @location(1) sprite_layer: u32,
};

@group(1) @binding(0) var t_texture: texture_2d_array<f32>;
@group(1) @binding(1) var t_sampler: sampler;
@group(1) @binding(2) var t_texture1: texture_2d_array<f32>;

fn sample_sprite(uv: vec2<f32>, index: u32) -> vec4<f32> {
    let slot = index & 3u;
    let layer = (index >> 2u) & 0x7ffu;
    let page = index >> 13u;
    let offset = vec2<f32>(f32(slot & 1u), f32(slot >> 1u)) * 64.0;
    let atlas_uv = (uv + offset) * (1.0 / 128.0);
    if (page == 1u) {
        return textureSampleBias(t_texture1, t_sampler, atlas_uv, i32(layer), -0.5);
    }
    return textureSampleBias(t_texture, t_sampler, atlas_uv, i32(layer), -0.5);
}

@fragment
fn frag(in: VertexOut) {
    let uv = in.uv;
    let tex = sample_sprite(uv, in.sprite_layer);
    if (tex.a < 0.05) {
        discard;
    }
}
