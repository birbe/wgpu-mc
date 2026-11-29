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
            ├─ texture manager             texture arrays (fixed 64px layers)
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
- Block models are frozen into `Arc<BlockManager>` after registry bake. Section
  meshing reads the frozen model set without a `block_manager` lock.
- Terrain textures are `texture_2d_array` layers with a fixed layer size. The atlas
  allocator, `guillotiere`, atlas UV packing, and atlas lock set are gone.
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

Do not copy `BitStorage` / `PackedIntegerArray` data into Rust-owned storage. The Rust
mesher takes a borrowed view (`&[u64]` or equivalent) valid for the duration of the
meshing job. The same applies to palette and light arrays.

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

Important: `MemorySegment.ofArray(...)` is rejected by default downcalls on JDK 25
(`IllegalArgumentException: Heap segment not allowed`). It works with
`Linker.Option.critical(true)`, but a critical region must not be held for a long
meshing job. Options:

- JNI `GetPrimitiveArrayCritical` for the bake call (direct pointer, explicit
  release); this is the current preference because the bridge already keeps JNI for
  `create_device`.
- `Linker.Option.critical(true)` for short calls only.
- Copy the (small) section arrays into a native staging buffer if the critical window
  proves too long.

The ABI should make the choice explicit, not hide a copy.

### Tint and block-state callbacks

Do not call back into Java per face or per blockstate lookup. Push bulk data once:

- Block-state registry: Java sends the global state-id table and the per-state tint
  index/color data.
- Biome tint: Java sends per-section biome samples plus the biome color table, or a
  precomputed per-section tint array.
- The engine reads these tables during meshing.

This removes `helperGetBlockColor` / `helperSetBlockStateIndex`-style callbacks and
keeps the hot meshing path entirely native.

### Vertex format

Terrain vertices are now an explicit 16-byte struct instead of a hand-packed bit
format:

```rust
position: [u8; 3]      // section-local, 1/16 block units
normal_flags: u8       // 3 flags + 3-bit normal
uv: [u16; 2]
sprite_layer: u16
light: u8
ao: u8
color: [u8; 3]
padding: u8
```

The shader decodes four `u32` words per vertex and samples
`texture_2d_array` with `sprite_layer`. Splitting these fields into separate linear
vertex buffers is the next format step; the current struct is deliberately explicit
so that change is mechanical.

### Terrain coexistence

Keep Java terrain for comparison during the transition. Add a keybind (for example
`F6`) that toggles a flag:

- `engine terrain on`: skip Java's chunk-section submission and call the engine
  terrain path.
- `engine terrain off`: run Minecraft's normal terrain path.

The engine should be fed section data regardless of the toggle so switching is
instant.

### Push constants

Manifest uses named structs for readability, but the bridge/backend ABI passes raw
bytes because wgpu's `set_immediates` is byte-oriented. Named fields are compiled to
offsets at manifest load; runtime code only sees `&[u8]`.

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

The atlas has been removed. `render::texture_array::TextureArray` owns a
`texture_2d_array`; each sprite gets one layer. `SpriteTable`-style lookup is currently
the `get_sprite` map inside `TextureArray`.

Current implementation:
- 64×64 fixed layers, 2048 layers, RGBA8.
- Sprite UVs are local pixel coordinates; the shader divides by 64 and samples the
  sprite layer.
- Animated sprites are not implemented yet; the first frame is used.
- Oversized sprites are skipped with a warning.
- Vertex data carries `sprite_layer` in the terrain `Vertex` structure.

Next:
- Paging/grouping for packs larger than the layer budget.
- Per-layer mip generation.
- Animated sprite metadata and layer updates.
- Separate vertex streams (position/UV/light) once the format settles.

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

Prototype status: the `gpu_mesh` feature in `rust/wgpu-mc/src/gpu_mesh` now has a
fixed-slot section store, `SectionMeta` neighbour grid, full-cube compute meshing,
per-layer indirect commands, and a headless smoke test. See
[`GPU_MESHING_EXPERIMENT.md`](GPU_MESHING_EXPERIMENT.md) for layouts, measurements,
failure cases, and next steps. It is not wired into `Scene` or the Java bridge.

## Build status

- JDK 25 installed.
- Version bumps and wgpu 30 migration applied on `update/mc-26.3-wgpu30`.
- `cargo check --workspace` passes.
- Gradle dependency resolution fixed (Mojang-patched LWJGL).
- `./gradlew :wgpu-mc-fabric:compileJava` passes.
- Legacy Blaze3D bridge files were deleted from the Rust bridge; the Renderpearl
  bridge is the only active path. Removed: `blaze.rs`, `renderer.rs`, `palette.rs`,
  `pia.rs`, `lighting.rs`, `gl.rs`, `entity.rs` (old JNI), `alloc.rs`, and `settings.rs`.
  The old Java Blaze pipeline/mixins/access widener were removed as well.
- The block manager is frozen into `Arc<BlockManager>` after registry bake; section
  meshing reads it without a lock.
- `WmArena` was deleted.
- Atlas code was deleted; `TextureArray` is in use with fixed 64px layers.
- The demo crate is now an offscreen engine smoke test: it initialises the engine,
  builds a synthetic block model + section, bakes it, drains the chunk queue, and
  clears an offscreen target. It supports llvmpipe and does not need Minecraft.
- Terrain vertices use the explicit 16-byte struct above.

## Open decisions

- Section ABI: the bake call now uses one JNI critical payload buffer (palette,
  indices, light); no per-array copies remain. The next step is GPU-resident section
  data for the meshing experiment.
- Entity capture path for 26.3 `SubmitNode` / `ModelFeatureRenderer`.
- OIT integration once the engine owns transparency.
- Texture-array paging policy for very large resource packs.
- When to split terrain vertex attributes into separate linear buffers.
