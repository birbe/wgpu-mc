fn main() {
    let path = std::env::args().nth(1).unwrap();
    let src = std::fs::read_to_string(path).unwrap();
    match naga::front::wgsl::parse_str(&src) {
        Ok(module) => {
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            match validator.validate(&module) {
                Ok(_) => println!("ok"),
                Err(e) => println!("validation error: {e:?}"),
            }
        }
        Err(e) => println!("parse error: {e:?}"),
    }
}
