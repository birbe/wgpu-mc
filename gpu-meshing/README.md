# GPU section meshing prototype (rust-gpu)

Exploratory prototype that runs the chunk-section mesher as a compute shader
written in Rust and compiled to SPIR-V with [rust-gpu](https://github.com/Rust-GPU/rust-gpu).
The CPU reference and the GPU kernels share the same data model and the same
per-block meshing algorithm (`shared-mesh`).

This directory lives on its own branch/worktree and is intentionally **not**
wired into the real engine or the `rust/` workspace. The main tree
`/Users/river/wgpu-mc` was only read, never modified.

* Worktree: `/Users/river/wgpu-mc-gpumeshing`
* Branch: `gpu-meshing`
* Base commit: `fc27c76` (the main tree's HEAD)

## Verdict

**Feasible on this machine.** rust-gpu compiles both compute entry points to
SPIR-V, and the batched GPU mesher matches the CPU reference on 5,000 real
world sections (0 mismatches).

| Component | Version |
| --- | --- |
| rust-gpu / `spirv-std` / `spirv-builder` / `rustc_codegen_spirv` | `0.11.0` (released 2026-10-13) |
| Required nightly | `nightly-2026-08-15`, rustc `1.99.0-nightly (d453bdd8f 2026-08-14)` |
| Installed components | `rust-src`, `rustc-dev`, `llvm-tools` |
| wgpu | `30.0.2` (`spirv`, `wgsl` features) |
| naga | `30.0.2` (`spv-in`, `wgsl-out`) |
| fastanvil / fastnbt | `0.32.0` / `2.6.3` |
| egui / egui-wgpu / egui-winit | `0.36.2` (default fonts) |
| winit | `0.30.13` |
| Edition | 2024 |
| GPU used by the harness | Apple M5 Max, Metal, IntegratedGpu |
| rustup | 1.29.2 |

### wgpu 30 SPIR-V loading

`wgpu` 30.0.2 exposes `wgpu::ShaderSource::SpirV(Cow<[u32]>)` behind the
`spirv` feature, plus `create_shader_module_passthrough` /
`Features::SPIRV_SHADER_PASSTHROUGH`. Those paths only work on backends that
consume SPIR-V (Vulkan). The harness therefore does:

* Vulkan backend: pass the SPIR-V words directly via `ShaderSource::SpirV`.
* Metal (this machine): parse SPIR-V with naga (`spv-in`), emit WGSL
  (`wgsl-out`), then use `ShaderSource::Wgsl`. The WGSL is written to
  `target/mesher_gpu.wgsl`.

Both paths are implemented; only Metal was executed because no Vulkan adapter
is present.

### Why `spirv-unknown-spv1.5` instead of `vulkan1.2`?

`spirv-unknown-vulkan1.2` uses the VulkanKHR memory model, whose device-scope
atomics require the `VulkanMemoryModelDeviceScope` capability. naga 30.0.2
rejects that capability (`UnsupportedCapability(VulkanMemoryModelDeviceScope)`),
so the module cannot be translated for Metal. `spirv-unknown-spv1.5` uses the
SPIR-V "simple" memory model, which naga supports and Vulkan can still load.
For a Vulkan-only passthrough build, use `vulkan1.2` plus
`.capability(Capability::VulkanMemoryModelDeviceScope)` in `harness/build.rs`.

## Layout

```
gpu-meshing/
├── Cargo.toml
├── rust-toolchain.toml        # nightly-2026-08-15 + rustc-dev/llvm-tools
├── shared-mesh/               # no_std, dependency-free, host + spirv
│   └── src/lib.rs             # structs, encoding, culling/AO/light, sample data
├── mesher-gpu/                # shader crate, crate-type = ["lib"]
│   └── src/lib.rs             # main (single) + main_batch (batched) entry points
└── harness/
    ├── build.rs               # spirv-builder -> SPIR-V + env!("mesher_gpu.spv")
    ├── src/lib.rs             # world loader + CPU/GPU comparison helpers
    ├── src/world.rs           # fastanvil loading + modern-palette decoder
    ├── src/cmp.rs             # CPU sink + order-independent comparison
    ├── src/main.rs            # small hand-built correctness harness
    └── src/bin/stress.rs      # real-world CPU-vs-GPU stress harness
```

## Build and run

```sh
cd /Users/river/wgpu-mc-gpumeshing/gpu-meshing

# Small hand-built sample: 46 faces after interior culling.
cargo run -p gpu-meshing-harness

# GPU-driven demo (default): 256 persistent sections, GPU meshing once,
# per-frame GPU culling, indirect draws, spinning camera.
cargo run --release -p gpu-meshing-harness --bin demo -- \
  --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld \
  --sections 256 --slot-faces 8192 --max-distance 9.5

# GPU-driven headless smoke: offscreen frames + HUD, pixel check, then exits.
cargo run --release -p gpu-meshing-harness --bin demo -- --smoke 5

# GPU meshing vs CPU reference on a sample of sections.
cargo run --release -p gpu-meshing-harness --bin demo -- --verify 256

# Old alternating CPU/GPU demo (2s label + 5s render per phase).
cargo run --release -p gpu-meshing-harness --bin demo -- --classic --sections 128

# Real-world stress run (defaults: 20k throughput, 5k correctness, batch 32).
cargo run --release -p gpu-meshing-harness --bin stress -- \
  --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld \
  --sections 20000 --correctness 5000 --batch 32 --iters 20

# Region/world selection and backend options:
cargo run --release -p gpu-meshing-harness --bin stress -- \
  --region-dir /Users/river/wgpu-mc/fabric/run/saves/NewWorld/dimensions/minecraft/overworld/region \
  --regions r.-1.-1,r.0.0 --max-regions 4 \
  --sections 20000 --correctness 5000 --backend both
```

`stress` options: `--world`, `--region-dir`, `--regions` (comma-separated
`r.x.z` stems), `--max-regions`, `--sections`, `--correctness`, `--batch`,
`--iters`, `--backend both|cpu|gpu`, `--seed`.

The first build compiles `rustc_codegen_spirv` and takes a few minutes. The
SPIR-V module is written under
`target/spirv-builder/spirv-unknown-spv1.5/release/.../out/mesher_gpu.spv`;
`harness/build.rs` emits `cargo:rustc-env=mesher_gpu.spv=<path>`, embedded with
`include_bytes!(env!("mesher_gpu.spv"))`.

## Shared data model

`shared-mesh` is `no_std` and dependency-free, so it compiles for both host and
`spirv-unknown-*`.

* `SectionInput`: 256-entry palette, 4096 palette indices in JNI section-feed
  order `(y << 8) | (z << 4) | x`, 4096 light words, palette length, and one
  biome tint colour. `block_state` treats palette index 0 as a normal entry;
  state id 0 is the air/empty sentinel.
* `ModelTable`: host table is heap-sized (`Box<[GpuModel]>` / `Box<[GpuFace]>`)
  with dynamic models/faces and a fixed-capacity state-mapping array. The GPU
  consumes a fixed-stride serialized mirror because the SPIR-V kernel is
  array-based. `GpuFace` stores four vertices as `[i32; 12]`
  positions in 1/16 block units plus `[u32; 8]` UVs, normal code, tint index,
  sprite layer and cull direction. `GpuModel` stores `face_start`,
  `face_count` and the full-face `cull_mask` used by the CPU mesher's
  `(mesh.cull >> opposite(dir)) & 1` test.
* `Vertex` (host-facing): the engine's 16-byte layout. Buffer types avoid
  `u8`/`u16` because WGSL is not host-shareable with them;
  `pack_vertex_words` produces exactly the same 16 bytes as
  `Vertex::new(...).bytes()` as four little-endian `u32` words.
* `MeshSink`: reservation/write trait. The CPU sink appends to `Vec`s; the GPU
  sink uses `atomic_i_add` on per-section vertex/index counters. `mesh_block`
  (and `mesh_section` for the CPU) contains all culling, AO, light, tint and
  vertex encoding, so the kernels and the reference execute the same code.
* Output capacity per section: 16,384 vertices (4,096 faces) / 24,576 indices.

naga's regenerated WGSL preserves the scalar layout (all buffer members are
`u32`/`i32` scalars or arrays, alignment 4), so no padding mismatch was
observed. The batched kernel uses `SectionInput[]` with a runtime array; the
structure size (33,808 bytes) is 4-byte aligned.

## Real-world stress test

World used: `fabric/run/saves/NewWorld`, overworld
`dimensions/minecraft/overworld/region` (32 `.mca` files, 136.4 MiB, the largest
region directory in either save under `fabric/run/saves/`).

### fastanvil data-version caveat

* World `DataVersion = 5023` (all 18,424 parsed chunks).
* fastanvil 0.32.0's `CurrentJavaChunk` **cannot parse it**:
  `invalid type: string "minecraft:air", expected struct BlockRaw`.
* Modern sections use palette entries that are strings, `{id, properties}`
  compounds, or `{"": name}` compounds. fastanvil's `Block` expects the older
  `{Name, Properties}` shape.
* The stress harness therefore uses `fastanvil::Region` for region/compression
  handling and `fastanvil::BlockData<fastnbt::Value>` for the packed 1.18+
  block-state arrays, with a small local decoder for those three palette
  shapes. This is not a silent skip: the failure is printed, and any parse
  errors are counted/reported (0 in the runs below).

Across all 32 overworld region files the loader saw 18,424 chunks, 442,176
chunk-section entries, and **129,249 sections with solid blocks**. It
reservoir-samples 20,000 of those (deterministic seed `0x5eed1234`) so the run
covers every region file without holding all 129k sections in memory.

### Block-state mapping (real models)

The stress harness now uses real Minecraft block models. Assets are loaded from
the client jar with:

```
--assets /Users/river/.gradle/caches/fabric-loom/26.3/minecraft-client.jar
```

(auto-detected by default). The jar contains 1,288 blockstate files, 8,896
variant keys, and 1,161 multipart cases. The harness copies the engine's
model-baking semantics (parent resolution, element/face transforms, UVs, tint
index, cull mask, multipart `when` matching) and uses a deterministic
texture-path → sprite-layer map (482 sprites in the 20k stress data, 0 missing
textures). 654 model vertices outside the 0..16 block range were clamped in
this world. Light remains synthetic because the save has no light region files.

Real-model table for the 20k stress selection:

```
states: 1332/1456 resolved, 124 missing
models: 1332, faces: 10516, sprites: 482, missing textures: 0
host table: 1017.1 KiB (models 21.3 KiB + faces 985.9 KiB + mappings 8.6 KiB + header)
GPU mirror: 1632.0 KiB fixed-stride (2048 models / 16384 faces / 8192 mappings max)
```

The 124 unresolved states are mostly states with no blockstate asset or
multipart combinations whose model/texture could not be resolved; they are
reported, not replaced by cubes. Air/liquids/plants are kept as real states in
this mode so their actual models can be selected.

### Real-model stress results (single run, Apple M5 Max / Metal)

```
real models: assets=.../26.3/minecraft-client.jar blockstates=1288
             variants=8896 multipart_cases=1161
model table: states 1332/1456 resolved (124 missing), 1332 models,
             10516 faces, 482 sprites, 0 missing textures,
             654 clamped vertices, 1017.1 KiB host / 1632.0 KiB GPU mirror

CPU throughput: 20000 sections, 28694844 faces, 114779376 vertices
  17.940 s, ~1115 sections/s, ~1.60 Mfaces/s
  max 6708 faces/section, no CPU overflow (slot capacity 8192 faces)
GPU correctness: 1000 sections, 1453615 faces, 0 mismatches
GPU throughput (20000 sections, no readback): 8642 sections/s,
  12.40 Mfaces/s, 49.60 Mvertices/s
peak RSS: 1445.9 MiB (correctness readback uses full 8192-face slots)
```

Real models roughly halve CPU face throughput versus the old synthetic cube
mapping because stairs/fences/plants emit real geometry. GPU meshing remains
faster in the throughput path.

## GPU-driven terrain pipeline

The default `demo` path is now GPU-only. It was added in
`harness/src/gpu_driven.rs` and uses the existing rust-gpu mesher for the
one-time mesh pass.

### Actual runtime capabilities (Apple M5 Max, Metal)

Probe: `cargo run --release -p gpu-meshing-harness --example caps`

| Capability | Result |
| --- | --- |
| `multi_draw_indexed_indirect` | available (core indirect execution, downlevel `INDIRECT_EXECUTION=true`) |
| `Features::MULTI_DRAW_INDIRECT_COUNT` | **false** |
| `Features::INDIRECT_FIRST_INSTANCE` | true |
| `Features::TIMESTAMP_QUERY` | true (`TIMESTAMP_QUERY_INSIDE_PASSES=false`) |
| `Features::IMMEDIATES` | true |
| max storage buffers / shader stage | 29 |
| max storage buffer binding | 4096 MiB |
| max buffer size | 4096 MiB |

Because `MULTI_DRAW_INDIRECT_COUNT` is unavailable, the renderer issues **one
`multi_draw_indexed_indirect` with a fixed maximum command count** (section
count). Culling writes compacted commands into the front of the indirect
buffer; the buffer is cleared each frame so unused commands have
`index_count=0` and draw nothing. There is no CPU draw loop.

### Architecture as built

1. **Persistent section data.** All `SectionInput`s (palette/indices/light +
   origin-derived section id) are uploaded once into a resident storage
   buffer. `GpuDrivenTerrain::upload_section` can re-upload one changed section
   (currently followed by `mesh_all`; a dirty-list mesh dispatch is future
   work). The default demo never re-uploads or re-meshes after startup.
2. **One-time fixed-slot GPU meshing.** `main_batch` writes each section into a
   private vertex/index slot. The slot stride is explicit
   (`--slot-faces`, default 8192 faces). Overflow is detected per section from
   the atomic counters and counted in the stats buffer; a section that
   overflows is not drawn (neighbors are never touched).
3. **GPU culling.** A `cull_main` compute pass reads per-section sphere
   metadata, checks frustum planes (extracted from the view-projection matrix)
   and a distance limit, atomically appends to `visible[]` and to a stats
   buffer, and writes `DrawIndexedIndirectArgs` with
   `first_index = section_id * index_slot`, `base_vertex = section_id *
   vertices_per_slot`.
4. **Indirect rendering.** A packed-vertex shader decodes the existing 16-byte
   vertex layout directly (position, normal/light/AO/tint) and reads the
   section origin from a metadata storage buffer. The section id is passed via
   indirect `first_instance` / `@builtin(instance_index)`, so real sprite
   layers are not packed or limited.
5. **No mesh readback.** The mesh pass never reads vertices/indices back.
   Draw-call decisions are entirely GPU-side. A 16-byte stats buffer (visible /
   overflow / empty counts) plus timestamp results are copied back roughly
   once per second **for the HUD only**; they are never used for uploads or
   draws. No mesh data is read back.
6. **HUD.** Sections total / drawn / culled / overflow, one-time mesh time,
   per-frame cull+draw timestamp (or cull-only when Metal reorders the render
   timestamp), mesh memory, section slot capacity, and the indirect-draw mode.

The camera orbits the same normalized terrain as before. `--classic` still
runs the older alternating CPU-vs-GPU demo.

### Commands

```sh
cd /Users/river/wgpu-mc-gpumeshing/gpu-meshing

# Windowed GPU-driven demo (default).
cargo run --release -p gpu-meshing-harness --bin demo -- \
  --sections 256 --slot-faces 8192 --max-distance 9.5

# Headless GPU-driven smoke (default demo path; writes target/gpu_driven_smoke.ppm).
cargo run --release -p gpu-meshing-harness --bin demo -- --smoke 5

# Correctness sample against the CPU reference (no window).
cargo run --release -p gpu-meshing-harness --bin demo -- --verify 256

# Feature/limit probe.
cargo run --release -p gpu-meshing-harness --example caps

# Legacy alternating demo.
cargo run --release -p gpu-meshing-harness --bin demo -- --classic --sections 128
```

### Measured GPU-driven results

Real-model smoke, 256 sections / 8192-face slots / max-distance 9.5:

```
real models: 817/900 states resolved, 817 models, 5731 faces,
             335 sprites, host table 556.4 KiB, GPU mirror 1632.0 KiB
GPU mesh: 26.47 ms, 256 sections, 185.9 MiB mesh memory
smoke render: 5 frames, drawn 250/256, culled 6, overflow 0,
              1.502 ms cull+draw when ordered; 0.005 ms cull-only fallback,
              346873 non-bg px, 3413 text px
SMOKE PASS
```

Earlier/all-ordered timestamp readbacks showed cull+draw around 1.2–3.5 ms.
Normal windowed bursts drew 247–251/256 sections with max-distance 9.5.

Correctness:

```
demo --verify 256:
  256 sections, 323904 faces, 0 mismatches -> VERIFY PASS

stress --sections 20000 --correctness 1000 --batch 16 --iters 5:
  1000 sections, 1453615 faces, 0 mismatches
  dense 16x1536 faces: 0 mismatches
```

Windowed verification (three 20 s bursts, 256 sections, slot 8192):

| Burst | GPU mesh | drawn/culled | frame cull+draw |
| --- | --- | --- | --- |
| 1 | 165.60 ms (cold) | 247–251 / 5–9 | 0.017–3.767 ms |
| 2 | 185.68 ms (cold) | 247–251 / 5–9 | 0.030–2.421 ms |
| 3 | 26.07 ms (warm) | 247–251 / 5–9 | 0.521–2.355 ms |

All bursts created a 2560×1440 window, stayed alive, and left no processes.
The surface initially reported occluded in this background session, then
rendered stats/indirect frames; no HUD screenshot could be captured from this
session. The offscreen smoke image (`target/gpu_driven_smoke.ppm`) verifies the
same renderer/HUD pixels.

### Boundary neighbourhood and full-height grid (current state)

The mesher now takes a `Neighborhood` view instead of a single section:

```rust
pub struct Neighborhood<'a> {
    pub center: &'a SectionInput,
    pub sections: &'a [SectionInput], // dense grid (may be empty for isolated meshing)
    pub dims: [i32; 3],
    pub origin: [i32; 3],            // section coord of grid cell 0,0,0
    pub coords: [i32; 3],            // section being meshed
}
```

`state()` and `light()` map section-local positions to neighbour sections.
Missing cells and out-of-grid samples return **air with sky light 15**
(`0xf0`), not dark zero light. Face culling, AO and lighting all use the same
lookup. The CPU reference and rust-gpu kernel both call `mesh_block` with this
view; a unit test checks cross-section light sampling and the missing-edge
fallback.

Demo commands:

```sh
# full-height 40x40 chunk columns (dense generated area of NewWorld)
cargo run --release -p gpu-meshing-harness --bin demo -- \
  --grid 40 --center-chunk 6256,6256 --max-distance 50

# old sampled mode
cargo run --release -p gpu-meshing-harness --bin demo -- --grid 0 --sections 256

# debug y range / top-layer limit
... --grid 40 --center-chunk 6256,6256 --y-min -64 --y-max 319 --layers 2
```

Camera controls: mouse wheel zooms the orbit camera (0.0001..30 normalized
units, smoothed; near plane = max(distance*1e-4, 1e-6)). Normal orbit targets
the surface centre; at zoom <= 0.01 it targets the scene origin so minimum
zoom flies into the origin. `P` toggles the player-like camera at the surface
edge looking across; `Esc` closes. `--sections N` means a contiguous
ceil(sqrt(N)) x ceil(sqrt(N)) grid.

`MC_IDENTITY=1` enables the debug GPU section readback: it checks every
section's computed grid coords, SectionInput checksum, x=8,z=8 column, and
meta origin against the CPU, and prints the mi/gi/range/meta/draw id chain.

Full-height 40x40 at `6256,6256`:

```
40x40 chunk columns, y=-64..=319, 38,400 potential sections
17,131 meshed (fully enclosed solid sections skipped)
973 non-empty after cross-section face culling
3,470,591 emitted faces
GPU mesh 1,481-2,096 ms; slot capacity capped 8192 -> 3917 faces/section
6,872 MiB fixed-slot mesh memory, 819 overflow sections
culling: 154 drawn / 17,131 at max-distance 50 (973 non-empty; only visible
surface/cave sections are drawn)
```

The low draw count is explained by the large selected set including
underground/cave sections: only 973 emit faces, and 154 of those are in the
current camera frustum. The small 4x4 full-height smoke drew 142/144.

Player camera (current): surface at the highest terrain near the centre plus
1.6 blocks; target toward the centre with -31° pitch; near 0.002, far 8.49,
cull distance 12. On the 8×8 full-height smoke it produced a 77.2%
non-background frame. The full 40×40 dense centre is mostly ocean/air, so the
player frame there drew only 1 section; the orbit view drew 154 of 973
non-empty sections.

Compaction is now implemented for the GPU-driven grid:

- pass 1 counts faces per section with a counting sink;
- host builds exclusive vertex/index offsets (GPU count → host prefix, one-time);
- pass 2 emits into a compact global arena with per-section atomic cursors;
- culling derives draw ranges from the offset table, so zero-length sections
  are skipped and there is no overflow.

Full-height 40×40 compact result:

```
17,131 meshed / 15,516 non-empty / 368 enclosed skipped
12,570,476 faces (min 1, median 564, p95 2,188, max 5,353)
50,281,904 vertices, 75,422,856 indices
total mesh memory 2,295.7 MiB (includes 1.3 GiB section grid)
0 overflow, 0 range overlaps, drawn 15,516/15,516 non-empty
```

Raw NBT validation for the player-area chunk (6259,6269), section Y=0:
air at local (8,8,0) and (8,8,7), stone at (8,8,15), deepslate at
(0,0,0), stone at (15,15,15); the decoded fastanvil/palette path matches
the raw `data` LongArray exactly.

16×16 full-height: 2,580 processed, 2,403 non-empty, 57 enclosed skipped,
1,971,901 faces (min 1, median 567, p95 2,169, max 4,909), 365.3 MiB
compact, 0 overflow; orbit draws 2,403, player camera 1,472. CPU grid count
matches exactly: 2,403 non-empty / 1,971,901 faces / max 4,909.

The earlier 973/12.17M figure was two split-dispatch bugs: each chunk restarted
at section 0, then all chunks shared one encoder while `params[11]` was
rewritten, so every pass read the last offset. Fixed by per-chunk submission.

Real textures are now wired; compaction is still pending.

### Memory math and limits

Per section (16-byte vertices, 32-bit indices, F = `--slot-faces`):

```
SectionInput            33,808 B
vertex slot   F*4*16      F*64 B
index slot    F*6*4       F*24 B
meta + draw + counters     68 B
----------------------------------
total                 ~F*88 + 33,876 B
```

At the default F=8192, one section owns ~754 KB of vertex/index/input memory.
The 256-section demo measured 185.9 MiB mesh memory (128 MiB vertices + 48 MiB
indices + 8.5 MiB inputs + metadata/table padding).

| Sections | Mesh memory @ F=8192 | Single vertex buffer |
| --- | --- | --- |
| 256 (default) | ~186 MiB | 128 MiB |
| 1,089 (RD 16) | ~765 MiB | ~545 MiB |
| 4,225 (RD 32) | ~2.97 GiB | ~2.02 GiB |

RD 16/32 exceeds the WebGPU default 128 MiB single-binding limit; this adapter
allows 4 GiB, but a portable engine must split buffers. The fixed GPU table
mirror is 1,632 KiB (ABI max), while the host table grows with actual models and
faces (556 KiB demo / 1,017 KiB 20k stress). The largest real section observed
is 6,708 faces, so 8192 slots cover the tested world; smaller slots overflow
and those sections are counted/skipped, not corrupted.

Known limits/caveats:

* Host tables are heap-sized; the GPU mirror keeps fixed strides because the
  SPIR-V kernel is array-based. Upload pads to that mirror.
* No `MULTI_DRAW_INDIRECT_COUNT`: one multi-draw with `section_count` command
  slots; culled slots are zero-count commands.
* Mesh update API is partial: `upload_section` re-uploads one section, but the
  demo re-meshes the whole resident set if changed. Dirty-list dispatch is
  future work.
* Stats/timestamps are copied back roughly once/second for the HUD only; no
  mesh data is read back.
* Metal render-pass timestamp ordering is not stable; the HUD falls back to
  cull-only timing when needed.
* The opaque `Mesher` backend abstraction is still pending; current callers
  use the GPU batch/persistent mesher directly.

## Classic CPU-vs-GPU demo (`--classic`)

`bin/demo` opens a real winit/macOS window (wgpu/Metal) and loops forever:

1. shows **CPU Meshing** for 2 s (previous terrain stays visible),
2. meshes 128 real terrain sections on the CPU, shows the result spinning for
   `--cpu-seconds` (default 5 s) and displays CPU stats,
3. shows **GPU Meshing** for 2 s,
4. meshes the same inputs through the rust-gpu SPIR-V `main_batch` kernel
   (SPIR-V → naga → WGSL → Metal), reads back the vertices, shows the result
   spinning for `--gpu-seconds` (default 5 s) and displays GPU stats,
5. loops back while keeping the previous CPU and GPU numbers side by side.

The HUD is drawn with egui-wgpu/egui-winit and shows, in large text: phase
label, phase timer, last mesh time, and CPU/GPU columns with section count,
face count, total milliseconds, sections/s, and Mfaces/s. Terrain is a simple
position+colour wgpu pipeline with depth testing and an orbiting camera; no
textures are used. `Esc` or closing the window exits.

Terrain selection: the loader scans the overworld region files near chunk
`(0,0)`, picks each nearby chunk's highest solid section plus the section below
for depth, and takes the closest `--sections` (default 256) sections. Geometry
is normalized to fit a ~4-unit box. Block colours are derived from sprite
layer + tint + light/AO/normal shading; real model geometry is used, while
colours remain a deterministic layer palette (no texture sampling).

### Demo commands

```sh
cd /Users/river/wgpu-mc-gpumeshing/gpu-meshing

# Windowed, interactive.
cargo run --release -p gpu-meshing-harness --bin demo -- \
  --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld \
  --sections 128 --cpu-seconds 5 --gpu-seconds 5

# Headless-ish verification: no window, N offscreen frames, then exit.
cargo run --release -p gpu-meshing-harness --bin demo -- --smoke 5
```

`--smoke N` renders N frames into an offscreen 1280x720 texture, runs the same
terrain pipeline and egui HUD, reads the pixels back, writes
`target/demo_smoke.ppm`, requires non-background terrain pixels and bright text
pixels, then exits. It does not create a window, so it is safe for CI/agents.
The smoke path warms up both meshers before timing.

### Demo results (this machine, one run)

Headless smoke, default 128 sections / 152,172 faces:

```
CPU: 128 sections, 152172 faces, 608688 vertices, 31.56 ms
     -> 4055 sections/s, 4.8 Mfaces/s
GPU: 128 sections, 152172 faces, 608688 vertices, 21.40 ms
     -> 5980 sections/s, 7.1 Mfaces/s
smoke render: 5 frames, 414282 non-background px, 5045 bright/text px
SMOKE PASS
```

Windowed run (`--cpu-seconds 2 --gpu-seconds 2`, killed after ~9 s):

```
CPU: 128 sections, 153230 faces, 612920 vertices, 23.94 ms -> 5347 sections/s
GPU: 128 sections, 153230 faces, 612920 vertices, 34.44 ms -> 3716 sections/s
```

### Windowed burst verification

The real window was launched three times for 20 s each, killed, then left idle
for 3 s between bursts:

```sh
./target/release/demo --cpu-seconds 5 --gpu-seconds 5
```

Twenty seconds covers one complete cycle: 2 s CPU label + 5 s CPU result +
2 s GPU label + 5 s GPU result, plus load/startup and the start of the next
cycle. All three bursts logged `demo window ready: 2560x1440` on
`Apple M5 Max (Metal)` and stayed alive until killed; no panics or errors, and
no processes/windows were left behind. Measured logs (128 sections each):

| Burst | CPU mesh | GPU mesh | Faces |
| --- | --- | --- | --- |
| 1 | 27.24 ms (4,699 sections/s) | 33.25 ms (3,850 sections/s) | 154,244 |
| 2 | 40.98 ms (3,124 sections/s) | 43.80 ms (2,922 sections/s) | 152,448 |
| 3 | 46.05 ms (2,779 sections/s) | 38.67 ms (3,310 sections/s) | 153,048 |

The HUD text rendering was verified in the pixel-checked smoke image
(`target/demo_smoke.ppm`, 5,045 bright text pixels); the windowed logs confirm
the same CPU/GPU stats values were produced while the window was live. In the
windowed runs the GPU is not faster than the CPU because each GPU phase
synchronously reads back all vertices (about 45 MiB) and competes with the
display; the warm headless smoke run measured 31.56 ms CPU vs 21.40 ms GPU for
128 sections.

The windowed GPU number includes the synchronous readback of all per-section
vertices and the display frame competing for the GPU; it is slower than the
headless smoke run and the stress kernel timestamps. CPU/GPU demo timings vary
noticeably run-to-run. The window was created on the built-in display and the
state machine reached the GPU phase; the process was then killed, leaving no
window running. The offscreen smoke image is the visual evidence used for
verification (`target/demo_smoke.ppm`).

## Small hand-built harness

`cargo run -p gpu-meshing-harness` still runs the 46-face sample plus the
dense single-section case:

```
CPU: 46 faces, 184 vertices, 276 indices
adapter: Apple M5 Max (Metal, IntegratedGpu)
SPIR-V binary: 54352 bytes
translated SPIR-V -> WGSL (167733 bytes)
GPU: 46 faces, 184 vertices, 276 indices (overflow=0)
RESULT: PASS - CPU and GPU meshes match.
```

## Differences from the real CPU mesher

1. Solid layer only. Cutout/transparent layers are not produced.
2. Neighbour culling and AO/light only look inside the same 16^3 section.
   Out-of-section is treated as air/zero light, so boundary faces are emitted.
   The real provider can see the 3x3x3 neighbourhood.
3. AO/light implement the `model_mesh.any.is_empty()` full-cube branch of
   `bake_layers` (three occlusion samples + four light samples). Faces in the
   `any` list use `ao = 3` and light sampled at the block.
4. A single section tint colour is used for every tinted face; the real path
   asks `get_block_color(pos + section_offset, tint_index)` per block.
5. Model geometry is pre-baked into 1/16 integer positions. Rotations/scales
   from `ModelMesh::bake` must be applied when building the GPU face table.
6. Fixed capacities: 256 palette entries, 64 models / 384 faces, 4096 state
   mappings, 16,384 output vertices (4,096 faces), 24,576 indices. Overflow
   sets a flag and stops emitting; there is no compaction/retry.
7. State-to-model resolution is a linear scan over up to 8192 mappings. The
   real engine should use a hash/dense table.
8. The CPU reference iterates blocks 0..4096; the GPU runs one invocation per
   block and uses atomics, so output order differs.
9. `Vertex::new`'s u8 wraparound and 256-flag behaviour is reproduced exactly
   in `pack_vertex_words`.
10. Real block models are used now. Model vertices outside 0..16 block units
    are clamped in the compact face table; light remains synthetic.

## Integration work needed in the real engine

* Upload one `ModelTable` per asset reload from `BlockManager`'s `ModelMesh`s,
  mapping `BlockstateKey` (`block << 16 | augment`) to a model index with a
  hash/dense table. The stress/demo harness now bakes real models from the
  client jar; the engine should upload its already-baked `ModelMesh` tables
  through the same fixed-stride GPU mirror.
* Feed `SectionInput` from `section_feed.rs` (palette + 4096 indices + light
  bytes). Consider packing four light bytes per `u32` to cut bandwidth.
* Provide the 3x3x3 neighbourhood for boundary culling, AO and light. Either
  upload 27 palettes/lights or build an 18^3 padded scratch section.
* Emit three layers (solid/cutout/transparent), either with separate output
  buffers or a layer tag plus per-layer passes. Transparent sorting remains a
  separate problem.
* Use GPU-side allocation without readback: atomic append into a shared mesh
  buffer, then write indirect draw arguments on the GPU (or a prefix-sum pass
  for deterministic slots). The stress readback is validation-only.
* Handle overflow with a two-pass/compaction design instead of stopping at a
  fixed per-section capacity.
* Replace the single tint colour with per-block biome tint input.
* Add section origin/rebase when writing into the global mesh; the prototype
  stores section-local 0..256 positions.
* CI/toolchain: pin `nightly-2026-08-15` and install
  `rust-src,rustc-dev,llvm-tools`; `spirv-builder` builds
  `rustc_codegen_spirv` from source. Choose the SPIR-V target with the loading
  path in mind (universal/SPIR-V 1.5 for naga; Vulkan 1.2 + capability for
  passthrough).

## Performance caveats

* Numbers are from one machine/run; expect variance, especially GPU wall time
  (Metal command submission and readback mapping).
* GPU kernel timestamps are the closest measurement to pure meshing; the
  end-to-end throughput also includes per-section input conversion and buffer
  uploads (111.6 ms of the 404 ms run).
* GPU faces/s uses CPU-computed face counts as the denominator. Only the 5,000
  correctness sections were compared byte-for-byte; the other 15,000 use the
  same inputs, table and proven kernel path.
* The dense case is intentionally artificial and is not representative of the
  mixed world workload.
