//! GLSL shader shimming for Renderpearl host pipelines.
//!
//! Minecraft's GLSL compiler produces Vulkan-style combined image samplers. wgpu has
//! no combined sampler binding, and naga cannot parse the resulting SPIR-V. We reuse
//! the engine's existing sampler splitter by parsing the GLSL with the `glsl` crate,
//! splitting `sampler2D` into `texture2D` + `sampler`, and compiling the resulting
//! GLSL with wgpu's GLSL frontend.

use std::collections::HashMap;

use glsl::parser::Parse;
use glsl::syntax::{ExternalDeclaration, Preprocessor, PreprocessorVersion, ShaderStage};
use glsl::transpiler::glsl::show_translation_unit;
use glsl::visitor::HostMut;

use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};

use crate::preprocessing::{
    ForceWhite, MatrixPatcher, RemovePointSize, UniformAnnotator, shim_samplers,
};

/// Resolve `#include <minecraft:foo.glsl>` directives using Minecraft's shader
/// include files. SPIR-V's OpSource keeps these directives even though the compiled
/// module already has them expanded.
pub fn resolve_includes(source: &str, resource_provider: &dyn ResourceProvider) -> String {
    fn resolve(source: &str, resource_provider: &dyn ResourceProvider, depth: usize) -> String {
        if depth > 16 {
            return source.to_string();
        }

        let mut output = String::new();
        for line in source.lines() {
            let trimmed = line.trim();
            let include = trimmed
                .strip_prefix("#include")
                .or_else(|| trimmed.strip_prefix("#moj_import"))
                .map(str::trim);
            let Some(include) = include else {
                output.push_str(line);
                output.push('\n');
                continue;
            };
            let include = include
                .strip_prefix('<')
                .and_then(|value| value.strip_suffix('>'))
                .or_else(|| {
                    include
                        .strip_prefix('"')
                        .and_then(|value| value.strip_suffix('"'))
                });
            let Some(include) = include else {
                output.push_str(line);
                output.push('\n');
                continue;
            };
            let (namespace, file) = include.split_once(':').unwrap_or(("minecraft", include));
            let resource = ResourcePath::from(format!("{namespace}:shaders/include/{file}"));
            match resource_provider.get_string(&resource) {
                Some(included) => {
                    output.push_str(&resolve(&included, resource_provider, depth + 1))
                }
                None => log::warn!("missing shader include {}", resource.0),
            }
        }
        output
    }

    resolve(source, resource_provider, 0)
}

/// Shim one stage. `uniform_map` maps shimmed GLSL uniform names to `(set, binding)`.
pub fn shim_stage(
    source: &str,
    directives: &str,
    stage: naga::ShaderStage,
    uniform_map: &HashMap<String, (u32, u32)>,
    pipeline_name: &str,
) -> Result<String, String> {
    // SPIR-V's OpSource retains `#extension` directives, which cyntax does not
    // understand. They only affect GLSL compilation, not the shimmed AST.
    let source_without_extensions = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("#extension"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("{directives}\n{source_without_extensions}");
    let source_prefixed = source.clone();
    // cyntax (rev 20c1b1f) lexes `*=` as `-=`, which silently turns every
    // multiply-assign in Minecraft's shaders into a subtract (e.g.
    // `color *= lightMapColor`). Hide it from the preprocessor and restore it
    // afterwards until the fork is fixed upstream.
    const MUL_ASSIGN: &str = "__WGPU_MC_MUL_ASSIGN__";
    let protected = source.replace("*=", MUL_ASSIGN);
    let preprocessed = cyntax::preprocess_str(&protected, &[]).replace(MUL_ASSIGN, "*=");

    let mut shader =
        ShaderStage::parse(preprocessed).map_err(|e| format!("GLSL parse failed: {e:?}"))?;
    match stage {
        naga::ShaderStage::Vertex => {
            shader.visit_mut(&mut MatrixPatcher);
            shim_samplers(&mut shader, true);
        }
        naga::ShaderStage::Fragment => {
            shim_samplers(&mut shader, false);
            // Diagnostic: `WGPU_MC_FORCE_WHITE=item` replaces the fragment
            // output with solid white for matching pipelines, to separate
            // geometry/placement bugs from color or texture sampling bugs.
            if std::env::var("WGPU_MC_FORCE_WHITE").is_ok_and(|filter| {
                filter == "1"
                    || (!filter.is_empty()
                        && pipeline_name
                            .to_ascii_lowercase()
                            .contains(&filter.to_ascii_lowercase()))
            }) {
                shader.visit_mut(&mut ForceWhite);
            }
        }
        other_stage => {
            return Err(format!("unsupported shader stage {other_stage:?}"));
        }
    }

    shader.visit_mut(&mut UniformAnnotator {
        uniform_found: false,
        uniform_binding: None,
        uniform_sets: uniform_map.clone(),
        active: false,
    });
    shader.visit_mut(&mut RemovePointSize {
        is_point_var: false,
    });

    shader.0.0.insert(
        0,
        ExternalDeclaration::Preprocessor(Preprocessor::Version(PreprocessorVersion {
            version: 440,
            profile: None,
        })),
    );

    let mut out = String::new();
    show_translation_unit(&mut out, &shader);

    if std::env::var("WGPU_MC_DUMP_SHADER").is_ok_and(|filter| {
        filter == "1"
            || (!filter.is_empty()
                && pipeline_name
                    .to_ascii_lowercase()
                    .contains(&filter.to_ascii_lowercase()))
    }) {
        let stage_name = match stage {
            naga::ShaderStage::Vertex => "vert",
            naga::ShaderStage::Fragment => "frag",
            _ => "other",
        };
        let safe: String = pipeline_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let dir = std::env::temp_dir().join("wgpu_mc_shaders");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(
            dir.join(format!("{safe}.{stage_name}.in.glsl")),
            source_prefixed,
        );
        let _ = std::fs::write(dir.join(format!("{safe}.{stage_name}.out.glsl")), &out);
    }


    // naga's GLSL frontend only understands layout(binding = N); the annotator
    // emits layout(set = N, binding = M) because the engine's older path used
    // multiple descriptor sets. The Renderpearl backend uses a single set.
    Ok(out
        .replace("set = 0, ", "")
        .replace("set=0, ", "")
        .replace("set = 0,", "")
        .replace("set=0,", ""))
}
