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

use crate::preprocessing::{MatrixPatcher, RemovePointSize, UniformAnnotator, shim_samplers};

/// Shim one stage. `uniform_map` maps shimmed GLSL uniform names to `(set, binding)`.
pub fn shim_stage(
    source: &str,
    directives: &str,
    stage: naga::ShaderStage,
    uniform_map: &HashMap<String, (u32, u32)>,
) -> Result<String, String> {
    let source = format!("{directives}\n{source}");
    let preprocessed = cyntax::preprocess_str(&source, &[]);

    let mut shader =
        ShaderStage::parse(preprocessed).map_err(|e| format!("GLSL parse failed: {e:?}"))?;
    match stage {
        naga::ShaderStage::Vertex => {
            shader.visit_mut(&mut MatrixPatcher);
            shim_samplers(&mut shader, true);
        }
        naga::ShaderStage::Fragment => {
            shim_samplers(&mut shader, false);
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

    // naga's GLSL frontend only understands layout(binding = N); the annotator
    // emits layout(set = N, binding = M) because the engine's older path used
    // multiple descriptor sets. The Renderpearl backend uses a single set.
    Ok(out
        .replace("set = 0, ", "")
        .replace("set=0, ", "")
        .replace("set = 0,", "")
        .replace("set=0,", ""))
}
