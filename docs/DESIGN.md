# wgpu-mc — design notes and current direction

This file is the working design document for the 26.3 / wgpu 30 transition and the
engine reconnection. It is intentionally a living document; update it whenever a
mid-level decision changes.

## Goal

wgpu-mc is an independent, Minecraft-shaped renderer written in Rust. Minecraft is the
host: it supplies a window, input, world data, and UI draw lists, but the rendering
engine, render graph, pipeline definitions, terrain meshing, and entity rendering are
owned by wgpu-mc. The target is visual and behavioural parity with Minecraft, not an
implementation clone of Blaze3D/Renderpearl.

Near-term concession: Minecraft still owns the frame and the GUI/other host passes.
The engine records its terrain into Minecraft's main pass. This is integration step A;
full frame ownership comes later.

## Versions

- Minecraft: 26.3
- Fabric Loader: 0.20.1
- Fabric API: 0.167.0+26.3
- Loom: 1.17.21
- Gradle: 9.6.0
- Java: 25
- wgpu: 30.0.2
- naga: 30.x (SPIR-V ingestion)

## Architecture

```
Minecraft 26.3
  └─ Renderpearl host API
       ├─ WgpuBackend / WgpuSurface        window + surface adapter
       ├─ WgpuDevice / WgpuCommandEncoder  host command adapter
       │    └─ WgpuRenderPass              exposes the native wgpu pass
       └─ wgpu-mc engine
            ├─ RenderGraph (graph.yaml)    data-driven engine pipelines
            ├─ Scene                       sections, entity instances, sky, effects
            ├─ terrain mesher              mc::chunk / mc::block
            ├─ entity mesher               mc::entity
            ├─ texture manager             atlases now, texture arrays next
            └─ frame integration           records engine terrain into MC's pass
```

### Engine

- `wgpu-mc` is the engine crate. It is not legacy.
- `WmRenderer` owns the device, Minecraft state, and the chunk-update queue.
- `Scene` owns section storage, the shared chunk buffer, entity instances, sky state,
  render effects, and (for now) a depth texture.
- `RenderGraph` is the data-driven pipeline graph defined by `graph.yaml`.
- `mc::block` loads and bakes block models; `mc::chunk` meshes sections;
  `mc::entity` bakes entity models and instance transforms.
- `wgpu-mc-jni` is the bridge, not the renderer. It should stay thin: ABI, host
  object wrappers, and engine entry points.

### Host adapter

The Java backend implements Renderpearl's backend interfaces and translates them into
native calls. It should not own terrain or entity geometry. For now it owns:

- window/surface creation and presentation
- buffer/texture/sampler/pass plumbing
- compilation of Minecraft-provided SPIR-V pipelines
- the engine frame hook

### Frame flow (integration step A)

1. Minecraft creates the main render pass with the main colour/depth views.
2. `WgpuRenderPass` exposes the underlying `wgpu::RenderPass` to the bridge.
3. The bridge calls `engine.render_terrain_into_pass(pass, scene, camera, fog, lightmap)`.
4. The engine records its terrain pipelines into that pass.
5. Minecraft continues with entities, GUI, etc.

The engine borrows Minecraft's depth texture in this phase. `Scene` keeps its own depth
texture only for standalone/demo use.

## Engine reconnection work

- `create_device` (JNI; needs `JNIEnv` for the Minecraft resource provider) must create
  `WmRenderer`, create a `Scene`, set `RENDERER`, and load the shader graph.
- Restore the engine control surface: block/blockstate registration, `cacheBlockStates`,
  section baking, matrices, render effects, sky state, entity instances.
- Restore the engine render call. Today `RENDER_GRAPH` is built but never rendered.
- Feed sections from 26.3 `SectionCompiler` / `SectionRenderDispatcher` / `PalettedContainer`.
- Terrain first; entities are a second milestone; sky after terrain if needed.

### Section data

Use Panama's direct array access. Do not copy `BitStorage` / `PackedIntegerArray` data
into Rust-owned storage. The Rust mesher takes a borrowed view (`&[u64]` or equivalent)
valid for the duration of the meshing job. The same applies to palette and light arrays.

Proposed shape:

```rust
struct SectionSnapshot<'a> {
    palette: &'a [u32],        // global block-state ids
    storage: &'a [u64],        // BitStorage raw words
    bits: u32,
    sky_light: &'a [u8],
    block_light: &'a [u8],
    biome: &'a [u8],
    origin: IVec3,
}
```

The Java side exposes the arrays through Panama for the duration of the bake call.
Ownership and lifetime are explicit; no slab-backed copies.

## Data-driven shader pipeline

See [`PIPELINE_SPEC.md`](PIPELINE_SPEC.md) for the expanded manifest, compilation
flow, host-pipeline rules, and the combined-sampler issue.

The existing `graph.yaml` + `RenderGraph` + `shaderpack` design is the starting point.
It needs to be expanded, not replaced.

Requirements:

- Shader source can be WGSL, GLSL (compiled at build time), or SPIR-V (host-provided).
- Pipeline definitions are explicit: vertex layout, bind group layout, push constants,
  depth/stencil, blend, cull, topology, targets.
- Names are resolved to indices at load time; no runtime name hashing.
- SPIR-V is validated/reflected with naga.
- Two pipeline sources:
  - `Engine`: owned by wgpu-mc, defined by the manifest.
  - `Host`: supplied by Renderpearl as SPIR-V; compiled for GUI/other Minecraft passes.
- A `PipelineKey` caches compiled `wgpu::RenderPipeline` objects by structural hash.
- Hot reload for development.

The backend-side graph/renderer code may need cleanup; keep the manifest as the source
of truth and make the renderer consume it rather than hard-code pipeline state.

## Texture arrays

Atlases are a transitional artefact. The target is a `texture_2d_array` (or paged
array) with a sprite/layer index in the vertex data.

- Each sprite becomes an array layer, with mipmaps generated per layer.
- Animated sprites update their layer in place.
- Terrain/entity vertex formats gain a sprite/layer attribute.
- Sprites with very different sizes may require paging or grouping; decide after the
  first array implementation.
- Until the engine owns the terrain pass, Minecraft's `Sampler0` atlas path remains.

## GPU meshing (experiment, separate worktree)

Not assumed to be faster. It is an experiment to be measured. Mesh shaders are a
separate, stronger direction.

Possible shape:

- Mirror Java `PalettedContainer` data into GPU-resident section buffers.
- `SectionGrid` for O(1) neighbour lookup; `SectionMeta` with offsets, origin, revision.
- Compute meshing: per-section/per-tile workgroups emit packed quads into an append
  buffer with a workgroup-local atomic reserve.
- Vertex shader expands quads; or a mesh shader emits primitives from the quad buffer.
- Section visibility buffer for culling; indirect draw per layer.
- Hybrid fallback: GPU fast path for full cubes, CPU meshing for complex models until
  the model table is GPU-resident.

This work is isolated in a git worktree and reports back before merging.

## Build status

- JDK 25 installed.
- Version bumps and wgpu 30 migration applied on `update/mc-26.3-wgpu30`.
- `cargo check --workspace` passes.
- Gradle dependency resolution fixed (Mojang-patched LWJGL).
- `compileJava` currently fails as expected: the Java backend targets the removed
  Blaze3D API and must be ported to Renderpearl.

## Open decisions

- Exact Java helper callback location for the engine (old `dev.birb.wgpu.render.Wgpu`
  vs. the new bridge package).
- Section ABI: raw palette + `BitStorage` words (preferred) vs. old handle-based
  `JavaPalette` / `PackedIntegerArray`.
- When to switch terrain from Minecraft's atlas pipeline to the engine's texture-array
  pipeline.
- Entity capture path for 26.3 `SubmitNode` / `ModelFeatureRenderer`.
- OIT integration once the engine owns transparency.
