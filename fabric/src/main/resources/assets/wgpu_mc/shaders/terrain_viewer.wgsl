// Fragment shader for the Slang mesh path. The mesh stage (occlusion.slang)
// emits these five varyings; the fragment stage only samples the block sprite
// array and applies the packed light/AO/tint.
//
// Bind group 0 is reserved for the engine's @bg_mesh_intrinsics (task/mesh
// inputs and Hi-Z chain). Fragment bind groups are declared by the pipeline in
// graph_viewer.yaml, starting at group 1.

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,                         // sprite pixels
    @location(1) light: f32,                            // 0..255 packed light
    @location(2) ao: f32,                               // 0..3
    @interpolate(flat) @location(3) sprite_layer: u32,
    @interpolate(flat) @location(4) tint: u32,
};

@group(1) @binding(0) var t_texture: texture_2d_array<f32>;
@group(1) @binding(1) var t_sampler: sampler;

@fragment
fn frag(in: VertexOut) -> @location(0) vec4<f32> {
    // The block array stores one edge-extended sprite per 64px layer.
    let uv = in.uv * (1.0 / 64.0);
    let tex = textureSampleBias(t_texture, t_sampler, uv, i32(in.sprite_layer), -0.5);
    if (tex.a == 0.0) {
        discard;
    }

    // pack_vertex_words: low nibble = block light, high nibble = sky light.
    let block_light = (in.light % 16.0) / 15.0;
    let sky_light = floor(in.light / 16.0) / 15.0;
    let light = max(block_light, sky_light) * 0.7 + 0.3;
    let ao = 0.6 + 0.4 * (in.ao / 3.0);

    // The mesher byte-swaps the tint so the low byte is red.
    let tint = vec3<f32>(
        f32(in.tint & 0xffu),
        f32((in.tint >> 8u) & 0xffu),
        f32((in.tint >> 16u) & 0xffu),
    ) / 255.0;

    return vec4<f32>(tex.rgb * tint * light * ao, tex.a);
}
