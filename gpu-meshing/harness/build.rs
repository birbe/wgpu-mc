use std::path::PathBuf;

use spirv_builder::SpirvBuilder;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("../../rust/mesher-gpu");

    println!("cargo:rerun-if-changed={}", shader_dir.display());
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("../../rust/shared-mesh/src").display()
    );

    // SPIR-V 1.5 with the "simple" logical memory model. Vulkan1.2 targets use
    // the VulkanKHR memory model, whose device-scope atomics require the
    // VulkanMemoryModelDeviceScope capability, which naga does not implement.
    // The kernel is still ordinary SPIR-V; Vulkan can load both models.
    let mut builder = SpirvBuilder::new(&shader_dir, "spirv-unknown-spv1.5");
    builder.build_script.defaults = true;
    // Emits `cargo:rustc-env=mesher_gpu.spv=<path>`.
    builder.build_script.env_shader_spv_path = Some(true);
    builder
        .build()
        .expect("failed to compile mesher-gpu to SPIR-V");
}
