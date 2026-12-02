fn main() {
    // shared-mesh used to be a separate crate. Its source now lives in
    // wgpu-mc/src/mesher.rs and is included here. This flag removes the
    // renderer-only half of that file, which cannot compile for SPIR-V.
    println!("cargo:rustc-cfg=mesher_shared_only");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=../wgpu-mc/src/mesher.rs");
}
