use std::path::{Path, PathBuf};
use std::process::Command;

use cargo_lock::Lockfile;

/// Compiles every `.slang` file in `shaders/` to both Metal Shading Language
/// and SPIR-V in `shaders/gen/` using the slang compiler.
///
/// Outgoing platform selection happens in `graph.rs` via `cfg!(target_os)`:
/// macOS uses the `.msl` output, other platforms use the `.spv` output.
///
/// slangc is located in this order:
/// 1. the `SLANGC` environment variable
/// 2. `PATH`
/// 3. the winget shim directory (`%LOCALAPPDATA%\Microsoft\WinGet\Links`)
/// 4. `~/.slang/*/bin/slangc` (highest version wins)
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

    // Only watch the sources: generated outputs live in the same tree and
    // would otherwise trigger a rebuild on every compile.
    for src in &slang_files {
        println!("cargo:rerun-if-changed={}", src.display());
    }

    let mut failures = Vec::new();
    for src in &slang_files {
        // Import-only modules (section_common.slang) have no entry points and
        // cannot be compiled standalone.
        let Ok(source) = std::fs::read_to_string(src) else {
            failures.push(format!("failed to read shader source {}", src.display()));
            continue;
        };
        if !source.contains("[shader(") {
            continue;
        }

        let stem = src
            .file_stem()
            .expect("shader source has no file stem")
            .to_string_lossy();

        // Metal: a single MSL module carrying both taskMain and meshMain.
        {
            let out_path = gen_dir.join(format!("{stem}.msl"));
            let output = Command::new(slangc)
                .arg(src)
                .args(["-target", "metal"])
                .args(["-o", &out_path.to_string_lossy()])
                .output()
                .unwrap_or_else(|e| panic!("failed to run slangc ({}): {}", slangc.display(), e));

            if !output.status.success() {
                failures.push(format!(
                    "slang failed to compile {} for metal:\n{}",
                    src.display(),
                    String::from_utf8_lossy(&output.stderr)
                ));
            } else {
                if !output.stderr.is_empty() {
                    println!(
                        "cargo:warning=slangc {} (metal):\n{}",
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

        // SPIR-V: compile the task and mesh entry points into separate
        // modules. NVIDIA's Vulkan driver does not pass the task payload to
        // the mesh stage when both live in one module; it arrives as zero,
        // so every DispatchMesh silently emits nothing.
        for (stage_attr, entry, suffix) in [
            ("shader(\"task\")", "taskMain", "task"),
            ("shader(\"mesh\")", "meshMain", "mesh"),
        ] {
            if !source.contains(stage_attr) {
                continue;
            }
            let out_path = gen_dir.join(format!("{stem}.{suffix}.spv"));
            let output = Command::new(slangc)
                .arg(src)
                .args(["-target", "spirv"])
                .arg("-fvk-use-entrypoint-name")
                .args(["-entry", entry])
                .args(["-o", &out_path.to_string_lossy()])
                .output()
                .unwrap_or_else(|e| panic!("failed to run slangc ({}): {}", slangc.display(), e));

            if !output.status.success() {
                failures.push(format!(
                    "slang failed to compile {} ({entry}) for spirv:\n{}",
                    src.display(),
                    String::from_utf8_lossy(&output.stderr)
                ));
                continue;
            }

            if !output.stderr.is_empty() {
                println!(
                    "cargo:warning=slangc {} ({entry}):\n{}",
                    src.display(),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            println!(
                "cargo::rustc-env=WGPUMC_SLANG_SPV_{0}_{1}={2}",
                suffix.to_uppercase(),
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
    // Windows installers name the binary `slangc.exe`; Unix uses `slangc`.
    // Accept both so the lookup also works from e.g. an MSYS shell.
    let names = [
        format!("slangc{}", std::env::consts::EXE_SUFFIX),
        "slangc".to_string(),
    ];

    if let Some(path) = std::env::var_os("SLANGC") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
        // Allow SLANGC to point at the containing directory.
        if path.is_dir() {
            if let Some(found) = find_in_dir(&path, &names) {
                return Some(found);
            }
        }
    }

    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path_var| std::env::split_paths(&path_var).collect())
        .unwrap_or_default();

    // winget installs zip packages under its own directory and exposes the
    // executable through a shim in WinGet\Links. That shim is normally on
    // PATH, but IDEs started before the install keep a stale environment.
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        dirs.push(PathBuf::from(local).join("Microsoft/WinGet/Links"));
    }

    for dir in &dirs {
        if let Some(found) = find_in_dir(dir, &names) {
            return Some(found);
        }
    }

    // Fall back to the official installer's per-user directory.
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let mut versions: Vec<PathBuf> = std::fs::read_dir(PathBuf::from(home).join(".slang"))
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|dir| dir.join("bin").is_dir())
        .collect();
    versions.sort();
    versions
        .into_iter()
        .rev()
        .find_map(|dir| find_in_dir(&dir.join("bin"), &names))
}

fn find_in_dir(dir: &Path, names: &[String]) -> Option<PathBuf> {
    names
        .iter()
        .map(|name| dir.join(name))
        .find(|candidate| candidate.is_file())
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
