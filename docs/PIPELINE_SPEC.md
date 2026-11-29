# Pipeline and shader specification (draft)

This is the expanded spec for the data-driven pipeline layer. It is intentionally
separate from `DESIGN.md` so the manifest format can evolve without rewriting the
integration notes.

## Goals

- Pipelines are described by data, not by ad-hoc Java/Rust code.
- The engine owns its pipelines and shaders. Minecraft-provided pipelines are a
  separate `Host` source used for GUI/other passes until the engine owns them.
- Layouts, bindings, push constants, and render state are explicit.
- Names are resolved to indices at load time. Runtime code only uses indices.
- Shader reflection validates the manifest against the actual shader.
- The format must support variants (alpha test, OIT, debug, etc.) without duplicating
  the whole pipeline description.

## Sources

```text
EnginePipeline   -> wgpu-mc owns shader source and manifest entry
HostPipeline     -> Renderpearl supplies SPIR-V + CreateInfo; bridge wraps it
```

Both produce a `CompiledPipeline` containing one or more `wgpu::RenderPipeline`s
(with/without depth, variants) and a `PipelineKey`.

## Manifest

Proposed file: `assets/wgpu_mc/pipelines.yaml` (or one file per feature).

```yaml
version: 1

shaders:
  terrain_solid:
    vertex:   { source: shaders/terrain.vert.wgsl, entry: vs_main }
    fragment: { source: shaders/terrain.frag.wgsl, entry: fs_main }
    defines: { ALPHA_TEST: 0 }

    vertex_layout:
      - slot: 0
        stride: 24
        step: vertex
        attributes:
          - { name: position, location: 0, offset: 0,  format: float32x3 }
          - { name: uv,       location: 1, offset: 12, format: float32x2 }
          - { name: sprite,   location: 2, offset: 20, format: uint32 }
      - slot: 1
        stride: 16
        step: instance
        attributes:
          - { name: section,  location: 3, offset: 0,  format: sint32x3 }

    bind_groups:
      - set: 0
        bindings:
          - { name: camera,        binding: 0, type: uniform,        stage: vertex }
          - { name: terrain_info,  binding: 1, type: uniform,        stage: vertex }
          - { name: atlas,         binding: 2, type: texture_2d_array, stage: fragment }
          - { name: atlas_sampler, binding: 3, type: sampler,        stage: fragment }

    push_constants:
      size: 16
      members:
        - { name: section_origin, offset: 0, type: vec3i }

    render_state:
      topology: triangle_list
      cull: back
      depth: { test: less_equal, write: true }
      color_targets:
        - { format: rgba8_unorm, blend: none }

    variants:
      - { name: cutout, defines: { ALPHA_TEST: 1 } }
      - { name: translucent, color_targets: [ { format: rgba8_unorm, blend: translucent } ] }
```

### Types

- `source`: path relative to the pipeline file, or `builtin:` for embedded shaders.
- `step`: `vertex` or `instance` (wgpu has no arbitrary divisor; `stepRate > 1` is
  represented as instance step for now).
- `type`: `uniform`, `storage`, `texture_2d`, `texture_2d_array`, `sampler`,
  `texel_buffer`, `storage_texture`, `binding_array<...>`.
- `format`: the `GpuFormat` name, mapped to a wgpu format.
- `blend`: `none`, `alpha`, `premultiplied_alpha`, `translucent`, or an explicit
  factor/op block.
- `depth.test`: `never`, `less`, `less_equal`, `equal`, `not_equal`,
  `greater_equal`, `greater`, `always`.
- `topology`: `triangle_list`, `triangle_strip`, `line_list`, `line_strip`, `points`.

## Compilation

1. Load manifest entries.
2. Resolve variants (defines + overrides) into a `PipelineKey`.
3. Load/compile shaders:
   - WGSL: `wgpu::ShaderSource::Wgsl`.
   - GLSL: compile to SPIR-V at build time (or runtime via naga glsl-in).
   - SPIR-V: parse with naga, validate, use `ShaderSource::Naga` (the `naga-ir`
     feature) or `ShaderSource::SpirV` on Vulkan.
4. Reflect with naga: inputs, outputs, bindings, push constants.
5. Validate the manifest against reflection. Fail fast with a diff.
6. Build `wgpu::BindGroupLayout`, `PipelineLayout`, and `RenderPipeline`.
7. Cache by `PipelineKey`.

### Host pipelines

Minecraft supplies:
- `BackendRenderPipeline.CreateInfo` with `List<Shader>` (SPIR-V), vertex buffers,
  attribute bindings, a flattened uniform list, push constant size, depth state,
  polygon/cull, color targets, topology.
- The uniform list is flattened and binding indices are assigned in first-use order
  by `PipelineBuilder` (set 0). The bridge must follow that exact order.

Host pipeline compilation:
- Parse each SPIR-V module, reflect uniforms/push constants.
- Build a single bind group layout with entries in the order supplied.
- Use `CreateInfo` for vertex layout and render state.

### Combined image samplers (open issue)

Minecraft's GLSL is compiled by `GlslCompiler` to Vulkan-style SPIR-V. A
`sampler2D` becomes an `OpTypeSampledImage` variable. wgpu has no combined image
sampler binding type; naga 30.0.2 fails to parse the `OpLoad` of a combined sampler
(`InvalidId` in a minimal glslang test). Options:

1. **Reuse the existing GLSL sampler splitter** (preferred for host shaders):
   capture the GLSL source that Minecraft's `GlslCompiler` is about to compile,
   preprocess it, run `shim_samplers` + `RewriteFetches`, then compile the shimmed
   GLSL in the bridge. The frontend keeps its original `RenderPipeline` metadata
   (one combined-sampler uniform); the backend expands that one uniform into a
   texture binding and a sampler binding when building the wgpu layout.
2. **SPIR-V rewrite pass**: split combined sampler variables and rewrite
   `OpImageSample*` operands. More self-contained, more work.
3. **Vulkan-only passthrough**: does not solve wgpu's bind group layout limitation.

Engine-owned shaders use WGSL with separate texture/sampler bindings from the start,
so this only affects host pipelines.

The splitter path is implemented: `GlslCompilerMixin` captures the GLSL and active
defines keyed by SPIR-V hash, `shader_shim` reuses `shim_samplers` +
`UniformAnnotator`, and the backend expands one combined-sampler uniform into a
texture binding + sampler binding. The remaining work is runtime validation against
real 26.3 shaders.

## Runtime API

```rust
trait PipelineLibrary {
    fn compile(&self, key: PipelineKey) -> Result<Arc<CompiledPipeline>>;
    fn host_pipeline(&self, location: &str) -> Option<Arc<CompiledPipeline>>;
}

struct CompiledPipeline {
    with_depth: Option<wgpu::RenderPipeline>,
    without_depth: Option<wgpu::RenderPipeline>,
    layout: wgpu::PipelineLayout,
    bind_group_layout: wgpu::BindGroupLayout,
    // Index -> binding kind, for uniform validation.
    bindings: Vec<BindingKind>,
}
```

The render pass picks `with_depth`/`without_depth` from its own descriptor, not from
the pipeline declaration.

## Cleanup of the current graph

The current `render/graph.rs` mixes resource registry, pipeline creation, pass
recording, and shaderpack parsing. Split it:

- `shaderpack`: manifest parsing + validation only.
- `pipeline`: compile/cache pipelines.
- `resource`: bind group/resource registry.
- `graph`: ordering and pass execution.
- `geometry`: per-feature draw callbacks.

This keeps the graph spec stable while the backend changes.

## Push constants

Decision: named structs in the manifest, raw bytes at the ABI/runtime boundary.

- Authors get field names and offsets in `pipelines.yaml`.
- The loader compiles the struct to `(offset, size, type)` and validates it against
  shader reflection.
- `set_immediates`/the bridge ABI always passes `&[u8]`; no per-field native calls.
- This can be changed later without touching shaders.

## Open questions

- Manifest format: YAML vs. a Rust builder that serializes to a compact binary.
  YAML is better for humans; the binary spec is better for the bridge ABI.
- Whether host pipelines should be registered in the same library as engine pipelines.
- How to represent texture arrays/paged atlases in the manifest (one array, or
  multiple pages).
