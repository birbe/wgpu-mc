use std::path::{Path, PathBuf};
use std::process::Command;

use cargo_lock::Lockfile;

/// Compiles every `.slang` file in `shaders/` to Metal Shading Language in
/// `shaders/gen/` using the slang compiler (`slangc -target metal`).
///
/// slangc is located in this order:
/// 1. the `SLANGC` environment variable
/// 2. `PATH`
/// 3. `~/.slang/*/bin/slangc` (highest version wins)
fn compile_slang_shaders(manifest_dir: &Path, slangc: &Path) {
    let shader_dir = manifest_dir.join("shaders");
    let gen_dir = shader_dir.join("gen");
    std::fs::create_dir_all(&gen_dir).expect("failed to create shaders/gen directory");

    let mut slang_files: Vec<PathBuf> = Vec::new();
    collect_slang_files(&shader_dir, &mut slang_files);
    slang_files.sort();
    slang_files.dedup();

    if slang_files.is_empty() {
        return;
    }

    // Only watch the sources: generated .msl output lives in the same tree and
    // would otherwise trigger a rebuild on every compile.
    for src in &slang_files {
        println!("cargo:rerun-if-changed={}", src.display());
    }

    let mut source_args = Vec::with_capacity(slang_files.len());
    for src in &slang_files {
        source_args.push(src.as_os_str().to_owned());
    }

    let mut failures = Vec::new();
    for src in &slang_files {
        let stem = src
            .file_stem()
            .expect("shader source has no file stem")
            .to_string_lossy();
        let out_path = gen_dir.join(format!("{}.msl", stem));

        let output = Command::new(slangc)
            .arg(src)
            .args(["-target", "metal"])
            .args(["-o", &out_path.to_string_lossy()])
            .output()
            .unwrap_or_else(|e| panic!("failed to run slangc ({}): {}", slangc.display(), e));

        if !output.status.success() {
            failures.push(format!(
                "slang failed to compile {}:\n{}",
                src.display(),
                String::from_utf8_lossy(&output.stderr)
            ));
        } else {
            if !output.stderr.is_empty() {
                println!(
                    "cargo:warning=slangc {}:\n{}",
                    src.display(),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            println!(
                "cargo::rustc-env=WGPUMC_SLANG_MSL_{0}={1}",
                stem.to_uppercase(),
                out_path.display()
            );
        }
    }

    if !failures.is_empty() {
        panic!("{}", failures.join("\n"));
    }
}

fn collect_slang_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_dir() {
            // Skip the generated output directory.
            if path.file_name().is_some_and(|n| n == "gen") {
                continue;
            }
            collect_slang_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "slang") {
            out.push(path);
        }
    }
}

fn find_slangc() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SLANGC") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("slangc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    // Fall back to compilers installed under ~/.slang/<version>/bin.
    let home = std::env::var("HOME").ok()?;
    let mut versions: Vec<PathBuf> = std::fs::read_dir(PathBuf::from(home).join(".slang"))
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|dir| dir.join("bin/slangc").is_file())
        .collect();
    versions.sort();
    versions.pop().map(|dir| dir.join("bin/slangc"))
}

fn main() {
    let manifest_dir: PathBuf = std::env::var("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR is not set")
        .into();

    let shader_dir = manifest_dir.join("../mesher-gpu");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("src/mesher.rs").display()
    );
    let mut builder = spirv_builder::SpirvBuilder::new(shader_dir, "spirv-unknown-spv1.5");
    // hiz_next_mip queries the chain's base size (OpImageQuerySize).
    let mut builder = builder.capability(spirv_builder::Capability::ImageQuery);
    builder.build_script.defaults = true;
    builder.build_script.env_shader_spv_path = Some(true);
    builder.build().expect("failed to compile the block mesher");

    let lockfile_path = manifest_dir
        .ancestors()
        .find_map(|p| {
            let lockfile = p.join("Cargo.lock");
            lockfile.exists().then(|| lockfile.to_owned())
        })
        .expect("Could not find Cargo.lock");

    let lockfile = Lockfile::load(lockfile_path).unwrap();

    let wgpu = lockfile
        .packages
        .iter()
        .find(|p| p.name.as_str() == "wgpu")
        .expect("Could not find wgpu in Cargo.lock");

    println!("cargo::rustc-env=WGPUMC_WGPU_VER={}", wgpu.version);

    if let Some(slangc) = find_slangc() {
        compile_slang_shaders(&manifest_dir, &slangc);
    } else {
        println!(
            "cargo:warning=slangc not found; skipping slang shader compilation. \
             Set SLANGC, add slangc to PATH, or install under ~/.slang/ \
             (https://github.com/shader-slang/slang/releases)"
        );
    }
}
