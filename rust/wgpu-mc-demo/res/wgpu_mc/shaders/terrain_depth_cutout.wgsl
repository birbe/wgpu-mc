// Depth-only cutout prepass for the demo.
struct VertexOut {
    @location(0) uv: vec2<f32>,
    @interpolate(flat) @location(1) sprite_layer: u32,
};

@group(1) @binding(0) var t_texture: texture_2d_array<f32>;
@group(1) @binding(1) var t_sampler: sampler;

@fragment
fn frag(in: VertexOut) {
    let uv = in.uv * (1.0 / 64.0);
    let tex = textureSampleBias(t_texture, t_sampler, uv, i32(in.sprite_layer), -0.5);
    if (tex.a < 0.05) {
        discard;
    }
}
