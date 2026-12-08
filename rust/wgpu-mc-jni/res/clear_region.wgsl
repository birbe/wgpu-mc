const TRI = array(
    vec4(-1.0, 3.0, 0.0, 1.0),
    vec4(3.0, -1.0, 0.0, 1.0),
    vec4(-1.0, -1.0, 0.0, 1.0)
);

struct Params {
    color: u32,
    depth: f32
}

var<immediate> params: Params;

struct Vert {
    @builtin(position) pos: vec4<f32>,
    @location(0) col: vec4<f32>
}

@fragment
fn frag(in: Vert) -> @location(0) vec4<f32> {
    return in.col;
}

@vertex
fn vert(@builtin(vertex_index) index: u32) -> Vert {
    var v: Vert;
    v.pos = vec4<f32>(TRI[index].xy, params.depth, 1.0);
    v.col = unpack4x8unorm(params.color);
    return v;
}
