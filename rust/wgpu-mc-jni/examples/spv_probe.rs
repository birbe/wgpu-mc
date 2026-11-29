fn main() {
    let path = std::env::args().nth(1).expect("spv path");
    let bytes = std::fs::read(path).unwrap();
    let module = naga::front::spv::parse_u8_slice(&bytes, &Default::default()).unwrap();
    for (h, g) in module.global_variables.iter() {
        println!(
            "global {:?}: name={:?} space={:?} binding={:?} ty={:?}",
            h, g.name, g.space, g.binding, g.ty
        );
        println!("  type: {:?}", module.types[g.ty].inner);
    }
    for (h, f) in module.functions.iter() {
        println!("fn {:?} {:?}", h, f.name);
    }
}
