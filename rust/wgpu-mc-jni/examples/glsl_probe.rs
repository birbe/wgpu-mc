fn main() {
    for path in ["/tmp/test.vert", "/tmp/test.frag"] {
        let src = std::fs::read_to_string(path).unwrap();
        let stage = if path.ends_with("vert") {
            naga::ShaderStage::Vertex
        } else {
            naga::ShaderStage::Fragment
        };
        let mut frontend = naga::front::glsl::Frontend::default();
        let options = naga::front::glsl::Options {
            stage,
            defines: Default::default(),
        };
        match frontend.parse(&options, &src) {
            Ok(module) => println!("{path}: parsed, globals={}", module.global_variables.len()),
            Err(e) => println!("{path}: error: {e:?}"),
        }
    }
}
