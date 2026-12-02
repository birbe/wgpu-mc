// Debug overlay for one Hi-Z level. The bound texture is a single mip view;
// the vertex quad is stretched to the panel's viewport by the renderer.
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var hiz: texture_2d<f32>;

@vertex
fn vert(@location(0) p: vec2<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn frag(in: VertexOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hiz));
    let uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0) - 1.0 / dims);
    let coord = vec2<u32>(uv * dims);
    let depth = textureLoad(hiz, coord, 0).x;
    // Reversed-Z depths are tiny away from the near plane; scale them so the
    // chain's silhouettes are visible in the overlay.
    let value = clamp(depth * 64.0, 0.0, 1.0);
    return vec4<f32>(vec3<f32>(value), 1.0);
}
