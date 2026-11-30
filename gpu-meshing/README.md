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
  --sections 256 --slot-faces 4096 --max-distance 9.5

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
* `ModelTable`: 64 full-cube model variants (384 faces) and up to 4096
  state→model mappings. `GpuFace` stores four vertices as `[i32; 12]`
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

### Block-state mapping

This is synthetic geometry for stress, not real block models/textures:

* Air (`air`, `cave_air`, `void_air`), liquids (`water`, `lava`,
  `bubble_column`, kelp/seagrass), and small plants/flowers/crops/decoration
  (saplings, mushrooms, torches, rails, redstone wire, …) map to state 0 with
  **no model**.
* Every other block maps to a **full cube** with six cullable faces.
* 64 shared cube model variants are uploaded: 8 tinted and 56 untinted. Each
  distinct solid state is mapped deterministically with FNV-1a over its full
  state key (name + sorted properties) to one of the 64 variants. The mapping
  table has one entry per distinct solid state (1,272 in the run below).
* Tinted variants use the section tint colour `0x0059bd91`; untinted faces use
  white. Sprite layers are synthetic.
* The world has **no light region files**, so light is synthetic: sky nibble 15
  for empty cells, 0 for solid cells, block nibble 0. This is documented here
  rather than silently invented as real light.

### Results (single run, Apple M5 Max / Metal)

```
loaded 20000 solid sections (reservoir sample) from 32 region file(s),
  18424 chunks, 442176 chunk sections seen, 129249 solid candidates in 3.373 s
data versions: [5023]
fastanvil::CurrentJavaChunk FAILED: invalid type: string "minecraft:air",
  expected struct BlockRaw; using local modern-palette decoder
distinct solid states: 1272
model table: 64 models, 384 faces, 1272 mappings, 69.0 KiB

CPU throughput: 3.367 s total, 20000 sections, 30684912 faces, 122739648 vertices
  5940.0 sections/s, 9.11 Mfaces/s, 36.45 Mvertices/s
  max 3512 faces/section; CPU overflows=0
CPU per-section: median 0.153 ms, p95 0.259 ms, mean 0.165 ms

CPU correctness: 7666008 faces, median 0.153 ms/section, p95 0.273 ms/section
GPU correctness: 5000 sections, 7666008 faces, 30664032 vertices, mismatches=0
GPU correctness upload: median 0.192 ms/batch, p95 0.350 ms/batch (157 batches)
GPU correctness dispatch submit: median 0.056 ms/batch, p95 0.070 ms/batch
GPU correctness readback (copy+map): median 2.553 ms/batch, p95 5.228 ms/batch

GPU kernel bench: 32 sections/batch, 22 iterations
  wall (reset+dispatch+sync): median 1.059 ms/batch, p95 1.145 ms/batch
  GPU timestamp kernel: median 0.449 ms/batch, p95 0.461 ms/batch
    -> 71315.7 sections/s, 106.36 Mfaces/s

GPU throughput (20000 sections, no readback): 0.404 s total
  49480.3 sections/s, 75.91 Mfaces/s, 303.66 Mvertices/s
  upload enqueue 111.6 ms, dispatch enqueue 55.5 ms, 625 batches

dense worst case: 32 sections x 1536 faces = 49152 faces, mismatches=0
  wall: median 0.306 ms/batch, p95 0.326 ms/batch (104447 sections/s, 160.43 Mfaces/s)
  GPU timestamp kernel: median 0.157 ms/batch, p95 0.159 ms/batch
    -> 204201.4 sections/s, 313.65 Mfaces/s

peak RSS: 750.9 MiB; decoded section cache: 157.1 MiB; GPU buffers: 23.1 MiB
```

Methodology:

* Correctness sections are the first 5,000 of the deterministic shuffle; GPU
  and CPU consume the same `SectionInput`s. Comparison checks face/vertex/index
  counts, the sorted vertex multiset, the sorted per-face vertex-quad multiset,
  and the `[1,3,0,2,3,1]` index topology. Exact ordering is not compared
  because atomics assign slots in a non-deterministic order.
* CPU throughput includes `SectionSource -> SectionInput` conversion and
  `mesh_section`; outputs are discarded. Per-section timings exclude
  conversion.
* GPU “throughput” includes conversion, `queue.write_buffer` uploads, dispatch
  encoding and GPU execution, with **no readback**. Upload/dispatch enqueue
  times are reported separately.
* GPU timestamp numbers use `TIMESTAMP_QUERY` around the compute pass only
  (counter clear is outside the pass), so they exclude upload/readback/sync.
* The correctness pass copies full per-section output slots (16,384 vertices /
  24,576 indices) even though the largest real section has 3,512 faces; the
  readback numbers reflect that conservative copy.
* Dense is synthetic: 32 copies of a 16×16×16 solid-stone section (1,536
  boundary faces each).
* Peak RSS comes from `getrusage(RUSAGE_SELF)` on macOS. The reservation
  happens while parsing 442k section entries; the retained cache is only
  157 MiB.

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
   (`--slot-faces`, default 4096 faces). Overflow is detected per section from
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
   section origin from a metadata storage buffer. The section id is packed into
   the high bits of the vertex `sprite_layer` field (low 3 bits remain the
   sprite layer), so no extra vertex attribute is needed.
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
  --sections 256 --slot-faces 4096 --max-distance 9.5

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

Smoke, 256 sections / 4096-face slots / max-distance 9.5 (one run):

```
GPU mesh: 14.39 ms, 256 sections, 96.3 MiB mesh memory
smoke render: 5 frames, drawn 254 / 256, overflow 0,
              frame 0.008 ms (cull timestamp; render timestamp reordered),
              347409 non-bg px, 3364 text px
SMOKE PASS
```

During the same 5-frame smoke run the first stats readback reported
`drawn 251/256`, `cull+draw 1.790 ms`; the final readback reported 254/256 and a
reordered render timestamp, so the HUD fell back to cull-only 0.008 ms. The
cull+draw GPU time is therefore roughly 1–2 ms when Metal orders both timestamp
pairs; the render-pass timestamp is not always ordered.

Culling behavior:

* `--max-distance 9.5`: 252–254 of 256 sections drawn, 2–4 culled; terrain is
  visually complete.
* `--max-distance 8`: ~123/256 drawn (visible holes, useful for demonstrating
  culling).
* `--slot-faces 512` overflow test: mesh 10.16 ms, 54/256 drawn,
  **202 overflow**, 19.3 MiB mesh memory. Overflow is counted and those
  sections are skipped; no neighbor corruption.

Correctness: `--verify 256` compared 256 sections / 317,466 faces against
`mesh_cpu` and `cmp::compare`:

```
verify: 256 sections, 317466 faces, 0 mismatches
VERIFY PASS
```

Windowed verification (three 20 s bursts, 256 sections, max-distance 9.5):
all three created a 2560×1440 window, logged `GPU mesh: 18.74 / 90.37 /
16.81 ms`, stayed alive until killed, and left no processes. In this
background/locked macOS session the Metal surface reported
`timeout/occluded`, so the HUD was not captured from the window; the identical
GPU-driven render path and HUD were verified by the pixel-checked offscreen
smoke image. Window creation is logged
(`window: visible=Some(true) minimized=Some(false)`).

### Memory math and limits

Per section (16-byte vertices, 32-bit indices):

```
SectionInput            33,808 B
vertex slot   F*4*16      F*64 B
index slot    F*6*4       F*24 B
meta + draw + counters     68 B
----------------------------------
total                 ~F*88 + 33,876 B
```

For `F=4096`, that is ~394 KB/section. The measured 256-section mesh buffer is
96.3 MiB (64 MiB vertices + 24 MiB indices + 8.5 MiB inputs + metadata).

| Sections | Mesh memory @ F=4096 | Single vertex buffer |
| --- | --- | --- |
| 256 (default) | 96.3 MiB | 64 MiB |
| 1,089 (RD 16) | ~409 MiB | ~273 MiB |
| 4,225 (RD 32) | ~1.55 GiB | ~1.03 GiB |

RD 16/32 exceeds the WebGPU default 128 MiB storage-binding limit for the
single vertex buffer; this adapter allows 4 GiB, but a portable engine must
split buffers or use multiple bind groups. The fixed 4096-face slot covers the
largest real section observed in this world (3,512 faces); smaller slots
(e.g. 512) overflow and are counted/skipped. RD 32 with fixed slots is the
point where memory, not culling, becomes the limiting factor.

Known limits/caveats:

* No `MULTI_DRAW_INDIRECT_COUNT`: one multi-draw with `section_count` command
  slots per frame; culled slots are zero-count commands. This is O(total
  sections) command-buffer work, not O(visible).
* Mesh update API is partial: a single changed section can be re-uploaded, but
  the demo re-meshes the whole resident set if that happens. Dirty-list mesh
  dispatch is future work.
* Stats/timestamps use a throttled, non-blocking-for-submission readback for
  HUD numbers; no mesh vertices are ever read back.
* Metal timestamp writes across render passes are not always ordered; the HUD
  detects and falls back to cull-only timing.
* This macOS session is a background launchd session: windows are created and
  visible but the Metal surface is occluded. An interactive login session is
  required to see the window; the offscreen smoke path proves the renderer.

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
for depth, and takes the closest `--sections` (default 128) sections. Geometry
is normalized to fit a ~4-unit box. Block colours are derived from sprite
layer + tint + light/AO/normal shading; the mapping is synthetic as in the
stress harness.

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
7. State-to-model resolution is a linear scan over up to 4096 mappings. The
   real engine should use a hash/dense table.
8. The CPU reference iterates blocks 0..4096; the GPU runs one invocation per
   block and uses atomics, so output order differs.
9. `Vertex::new`'s u8 wraparound and 256-flag behaviour is reproduced exactly
   in `pack_vertex_words`.
10. The stress block mapping is synthetic (full cubes for everything not
    air/liquid/small-plant), not the real block models.

## Integration work needed in the real engine

* Upload one `ModelTable` per asset reload from `BlockManager`'s `ModelMesh`s,
  mapping `BlockstateKey` (`block << 16 | augment`) to a model index with a
  hash/dense table. The 64-variant table used by the stress harness is only a
  stand-in; real models can have more faces and non-cube geometry.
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
