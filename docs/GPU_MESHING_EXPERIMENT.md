# GPU section meshing experiment

Status: prototype on `experiment/gpu-meshing`. It is intentionally not merged into
the main worktree and is not wired into `Scene` or the Minecraft bridge. The
prototype compiles behind the `gpu_mesh` feature, validates its shaders with naga,
and passes a headless smoke test on the available llvmpipe adapters.

## What was built

- A GPU-resident section store with fixed 16x16x16 slots and a `SectionMeta` table.
- A compute meshing pass for full-cube blocks with cross-section face culling and AO.
- Per-layer quad arenas, a finalize pass that emits 16-byte non-indexed indirect
  draw commands, and a render shader that expands six vertices per quad.
- A headless smoke test that builds a 2x2x2 solid section grid and verifies the
  expected face count and a non-empty offscreen render.

## Files

Added:

| File | Purpose |
|---|---|
| `rust/wgpu-mc/src/gpu_mesh/mod.rs` | `GpuBlockTable`, `GpuMesher`, pipelines, bind groups, frame recording, naga test |
| `rust/wgpu-mc/src/gpu_mesh/layout.rs` | shared packed layouts, `BlockEntry`, `SectionMeta`, `MeshParams`, `DrawIndirect`, `Quad` |
| `rust/wgpu-mc/src/gpu_mesh/store.rs` | `GpuSectionStore`, `SectionSnapshot`, CPU mirror, neighbour-grid maintenance |
| `rust/wgpu-mc/src/gpu_mesh/shaders/mesh.wgsl` | compute meshing, workgroup reserve, cross-section sampling |
| `rust/wgpu-mc/src/gpu_mesh/shaders/finalize.wgsl` | per-layer counters -> indirect commands, counter reset |
| `rust/wgpu-mc/src/gpu_mesh/shaders/quad_expand.wgsl` | vertex-expands quads; debug fragment shader |
| `rust/wgpu-mc/examples/gpu_mesh_smoke.rs` | headless smoke test |
| `docs/GPU_MESHING_EXPERIMENT.md` | this report |

Changed:

| File | Change |
|---|---|
| `rust/wgpu-mc/Cargo.toml` | added `gpu_mesh` feature, example `required-features`, dev-deps `futures`/`env_logger` |
| `rust/wgpu-mc/src/lib.rs` | `#[cfg(feature = "gpu_mesh")] pub mod gpu_mesh;` |

No existing engine subsystem was rewritten.

## Section store and input model

`GpuSectionStore::new` allocates three storage buffers:

| Buffer | Element | Size | Usage |
|---|---|---|---|
| section slots | 5120 `u32` per slot | `capacity * 20480` bytes | storage, copy-dst |
| section metadata | `SectionMeta`, 144 bytes | `capacity * 144` | storage, copy-dst |
| section origins | `vec4<i32>` per slot | `capacity * 16` | storage, copy-dst |

A slot is:

```
words[0..4096]    block-state id, index = x + z*16 + y*256
words[4096..5120] packed light, four bytes per word
                  byte = (sky << 4) | block
```

`SectionSnapshot<'a>` (`store.rs:27`) is the explicit upload API:

```rust
pub struct SectionSnapshot<'a> {
    pub origin: IVec3,
    pub blocks: &'a [u32],   // 4096
    pub light: &'a [u8],     // 4096
    pub layer_mask: u32,     // bit 0 solid, bit 1 cutout, bit 2 transparent
}
```

`insert` (`store.rs:137`) validates the lengths, keeps a CPU copy of only
origin/revision/layer-mask/neighbours, and uploads the slot plus metadata. It does
not keep a second copy of the block or light arrays. `remove` (`store.rs:181`) frees
the slot, clears its meta, and updates the 3x3x3 neighbourhood.
`refresh_all_neighbours` (`store.rs:200`) is available for bulk changes.

`SectionMeta` (`layout.rs:98`) is 144 bytes:

```
origin: vec4<i32>          // x, y, z section coordinates, fourth lane unused
revision: u32
slot: u32
flags: u32                 // bit 0 alive
layer_mask: u32
neighbor_slots: [i32; 27]  // index (dy+1)*9 + (dz+1)*3 + (dx+1), -1 absent
padding: u32
```

The neighbour grid is resolved on the CPU from a `HashMap<IVec3, slot>`. Inserting
or removing one section refreshes the grids of the 27 sections that can see it.

## Block table

`GpuBlockTable` (`mod.rs:58`) is an immutable storage buffer of 32-byte
`BlockEntry` values (`layout.rs:40`):

```
flags: u32                 // opaque, full_cube, tinted, layer bits 3..4
sprite_layers: [u32; 6]    // West, East, Down, Up, North, South
tint: u32                  // 0x00RRGGBB
```

Air is state 0. Only full-cube entries are meshed; anything else is ignored by the
prototype. `full_cube` marks solid (layer 0) cubes opaque for culling and leaves
cutout/transparent entries non-opaque.

## Quad layout

Each emitted face is six `u32` words (24 bytes), documented by `Quad::to_words`
(`layout.rs:154`):

| Word | Bits | Meaning |
|---|---|---|
| 0 | 0..7 / 8..15 / 16..23 / 24..31 | min x, y, z in section block units (0..16), direction 0..5 |
| 1 | same / 24..31 | max x, y, z, layer |
| 2 | 0..15 / 16..23 / 24..31 | sprite layer, packed light, four 2-bit AO values |
| 3 | 0..7 / 8..15 / 16..23 / 24..31 | u0, v0, u1, v1 in 1/64 texture units |
| 4 | 0..23 | tint 0x00RRGGBB |
| 5 | all | section slot |

Positions are section-local block units, not the engine's 1/16-block vertex format.
The render shader converts `origin * 16 + local` to world block coordinates. The
24-byte quad replaces a 64-byte four-vertex block plus 24 bytes of indices in the
current CPU path, but the comparison is not apples-to-apples until the texture and
model paths converge.

## Meshing pass

`mesh.wgsl` is dispatched as:

```
dispatch_workgroups(64, active_sections.len(), 3)
```

- `x` = one 4x4x4 block tile; 64 tiles cover a section.
- `y` = index into the active-slot list.
- `z` = render layer (solid/cutout/transparent).

Per workgroup:

1. Every thread checks one block. If it is a full cube in this layer, it tests the
   six faces against the neighbour grid and emits visible faces.
2. Faces append to a workgroup-local array through `atomicAdd` on a workgroup
   `atomic<u32>` (`mesh.wgsl:196`). The array is 384 quads x 6 words = 9216 bytes.
3. After `workgroupBarrier`, thread 0 performs one global
   `atomicAdd(&layer_counters[layer], local_quad_total)` (`mesh.wgsl:344`).
4. After a second barrier, all 64 threads copy the staged words to the reserved
   range in `quads`, clamping writes at the per-layer capacity.

This is a workgroup-local reserve plus a single global reserve per workgroup, not a
per-face global atomic and not a two-pass prefix. The trade-off is a 9216-byte
workgroup allocation and a copy through workgroup memory; the benefit is a small,
bounded number of global atomics (`active * 64 * 3` per frame).

Cross-section sampling (`mesh.wgsl:104`) maps a local coordinate that steps one
block outside the section into the matching neighbour slot. Missing neighbours are
air; missing light falls back to full sky light (`0xF0`). The real world light must
be supplied by the engine instead.

The compute pass skips a section/layer if the meta is dead or the layer mask bit is
clear. `layer_mask` avoids most work for sections that have no cutout/transparent
blocks, but the dispatch still includes all three layers.

No `var<immediate>`/push constants are used. Parameters are a uniform and storage
buffers, which keeps the prototype usable on the GL backend where immediates are not
supported.

## Finalize pass and draw plan

`finalize.wgsl` is dispatched as `(3, 1, 1)` in a separate compute pass, which
provides a global barrier after all meshing workgroups. Each invocation:

- reads and clamps the layer counter to `quad_capacity`,
- writes a 16-byte command:
  `vertex_count = count * 6`, `instance_count = 1`, `first_vertex = layer * capacity * 6`,
  `first_instance = 0`,
- resets the counter for the next frame.

The command buffer is storage, then copied to a separate `INDIRECT` buffer. The
prototype chose one non-indexed indirect draw per layer because:

- six vertices per quad removes the index buffer entirely,
- all sections of a layer share one arena, so there is no per-section CPU draw loop,
- `vertex_index` includes `first_vertex`, so `quad_expand.wgsl` addresses
  `quad_index = vertex_index / 6` without a per-draw uniform,
- three draws total instead of one draw per section.

Empty layers produce an all-zero indirect command and are harmless. The render
pass records all three draws; only the solid layer has geometry in the smoke test.

This is not necessarily the best plan for a real frame. Per-section culling and a
compacted draw list will probably beat three unconditional layer draws once the
world is large.

## Render expansion

`quad_expand.wgsl` has no vertex or index buffers. It reads the six-word quad,
reconstructs the four corners from the min/max pair and the face direction, reads
the section origin from a slot-to-origin storage buffer, and emits a world-space
triangle pair. The fragment shader is a debug shader: it shows normal shading,
light, AO, a UV checker, and the sprite layer. It does not sample the block texture
array yet.

Winding is not guaranteed, so the smoke pipeline uses `cull_mode: None`. A real
terrain pipeline should fix corner order and enable back-face culling.

## Running

```sh
cd rust

# Library and example compile.
cargo check -p wgpu-mc
cargo check -p wgpu-mc --features gpu_mesh --all-targets

# Shader naga validation + layout tests.
cargo test -p wgpu-mc --features gpu_mesh gpu_mesh::tests
cargo test -p wgpu-mc --features gpu_mesh gpu_mesh::layout::tests

# Headless smoke test. It chooses whatever adapter exists; on this machine that
# is Mesa llvmpipe's GL backend.
cargo run -p wgpu-mc --features gpu_mesh --example gpu_mesh_smoke
```

The test can be pointed at another backend with `WGPU_BACKEND`; it does not force
one. On this machine the Vulkan llvmpipe ICD is installed but disabled, so a
one-off Vulkan run was done with a temporary ICD manifest in `/tmp`:

```sh
VK_ICD_FILENAMES=/tmp/opencode/lvp_icd.json WGPU_BACKEND=vulkan \
  target/debug/examples/gpu_mesh_smoke
```

## Results

The environment is an `aarch64` VM with a virtio display and no usable hardware
GPU. All runs below are Mesa llvmpipe on CPU.

Smoke scene: 2x2x2 sections, all stone, 32x32x32 solid block cube.

- Generated commands: solid `vertex_count = 36864` (6144 quads), cutout and
  transparent empty. This matches the expected `6 * 32 * 32 = 6144` outer faces and
  proves interior faces were culled through the cross-section neighbour grid.
- Rendered target: 128,726 of 262,144 pixels lit (about 49%).
- Upload of 8 sections: ~0.47-0.69 ms CPU wall.
- Pipeline creation: ~10 ms on GL after warm-up (up to ~108 ms cold);
  ~19-21 ms on Vulkan llvmpipe.
- Record + submit for the full mesh/finalize/draw/copy frame: ~8-16 ms on GL,
  ~0.28 ms on Vulkan llvmpipe.
- Quad arena allocation: 589,824 bytes for 8192 quads per layer; actual solid data
  was 6144 quads x 24 bytes = 147,456 bytes.

These timings are not GPU performance data: llvmpipe executes on the CPU and the
CPU wall time includes driver work. Real measurements need GPU timestamp queries
and a hardware adapter.

## Estimated costs

Per active section:

- Section slot: 20,480 bytes.
- Meta: 144 bytes; origin: 16 bytes.
- Meshing workgroups: 64 per layer. The prototype dispatches 3 layers even when a
  section only has solid blocks; `layer_mask` exits those workgroups early.
- Global atomics: at most one per workgroup per layer (192 per section), not one per
  face.
- Emitted quad: 24 bytes, no index data.

For 4096 live sections:

- Section slots: 80 MiB.
- Metadata + origins: ~640 KiB.
- Workgroup count: 4096 x 64 x 3 = 786,432 before layer-mask exits.
- Quad arena is independent of section count; a 1M-quad-per-layer arena is
  72 MiB (3 x 1M x 24).

The cost model to validate on hardware is whether the extra vertex expansion and
per-layer dispatch outweigh the reduced CPU meshing, upload, and index traffic.
The prototype is not assumed to be faster.

## Failure cases and limitations

- Only full-cube blocks are meshed. Stairs, slabs, fences, models, and multipart
  blocks produce no GPU geometry. The CPU path remains the fallback.
- No texture sampling and no exact UV orientation. The sprite layer and UV rect are
  carried through, but the smoke shader only uses them for a debug pattern.
- No guaranteed winding; the smoke pipeline disables back-face culling.
- No frustum culling, occlusion culling, or per-section indirect draw list. Every
  live section is meshed every frame.
- Layer 1/2 geometry uses the same debug render pipeline as layer 0; blending and
  cutout rules are not configured.
- Missing neighbour sections are treated as air with full sky light.
- Light is one sample at the adjacent block. The CPU mesher averages four corner
  light samples; that averaging is another GPU pass or a texture fetch later.
- If a layer exceeds `quads_per_layer`, quads are dropped and the indirect count is
  clamped. The prototype has no overflow flag or readback diagnostic.
- Workgroup memory use is 9216 bytes; devices below that limit cannot run the pass.
- The store and mesher assume a single owner (frame/upload thread). There is no
  synchronization beyond wgpu queue ordering.
- `record_mesh` uploads the active list and params with `queue.write_buffer`.
  Calling it more than once in one submit would make both dispatches use the last
  values; use one mesher/record per submit, or stage per-frame params in-encoder.
- `GpuBlockTable` is immutable. A registry change needs a new table and mesher, or
  a new upload API and bind group.
- The 3x3x3 neighbour refresh performs up to 27 small meta writes per insert. This
  is fine for the smoke test, not for bulk world loading.
- Full `cargo test -p wgpu-mc --features gpu_mesh` still has a pre-existing failure
  in `render::shaderpack::tests::complete_file` (bad YAML fixture), unrelated to
  this module. The GPU-mesh tests pass.

## Mesh shader sketch

The natural next step is an experimental mesh-shader path, not a replacement for
the compute path yet. wgpu 30 exposes `Features::EXPERIMENTAL_MESH_SHADER`,
`Device::create_mesh_pipeline`, and `RenderPass::draw_mesh_tasks`.

Sketch:

- Keep the same section slot, meta, block table, and quad arena.
- Replace `quad_expand.wgsl` with a mesh shader that reads a small batch of quads
  per workgroup (for example 64 quads) and writes four vertices plus two triangles
  per quad through `mesh_output`/`primitive_index`.
- Dispatch mesh tasks from a compacted per-section draw list, or from the existing
  per-layer command counts.
- Expected benefit: no six-vertex duplication, no vertex shader per expanded vertex,
  and the ability to cull whole quads before rasterization.
- Cost: experimental feature, no GL/llvmpipe path, more backend variance, and a
  second pipeline to maintain.

This was not implemented because the available adapters do not expose the feature.

## Recommended next steps

1. Add GPU timestamp queries around the mesh and finalize passes and compare against
   the CPU `bake_layers` time on a real GPU and llvmpipe.
2. Add a CPU reference mesher for a small random section and compare packed quads,
   including cross-section AO and light.
3. Implement per-section culling and a compacted draw list; then compare per-section
   indirect draws with the one-draw-per-layer arena.
4. Reduce the three-layer dispatch to the layers actually present. A per-section
   layer mask in the active list or separate dispatch lists is the obvious step.
5. Move the block table to a GPU model table (cull flags, face UVs, tint, layer) so
   non-cube models can be meshed or passed through a hybrid path.
6. Sample `texture_2d_array` with the packed sprite layer and establish exact UV
   orientation and winding.
7. Batch meta uploads through a staging buffer and a single copy, and add a
   frame-safe params buffer.
8. Try the mesh-shader variant on hardware that exposes
   `EXPERIMENTAL_MESH_SHADER`.
9. Wire the store into `Scene` behind the feature only after the CPU/GPU comparison
   and culling work; keep the Java bridge unaware of the prototype for now.
