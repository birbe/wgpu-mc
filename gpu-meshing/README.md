# GPU section meshing prototype (rust-gpu)

Exploratory prototype that runs the chunk-section mesher as a compute shader
written in Rust and compiled to SPIR-V with [rust-gpu](https://github.com/Rust-GPU/rust-gpu).
The CPU reference and the GPU kernel share the same data model and the same
per-block meshing algorithm (`shared-mesh`).

This directory lives on its own branch/worktree and is intentionally **not**
wired into the real engine or the `rust/` workspace.

* Worktree: `/Users/river/wgpu-mc-gpumeshing`
* Branch: `gpu-meshing`
* Base commit: `fc27c76` (the main tree's HEAD)
* Main tree `/Users/river/wgpu-mc` was only read, never modified.

## Verdict

**Feasible on this machine.** The exact rust-gpu nightly is already installed,
the kernel compiles to SPIR-V, and the CPU/GPU comparison passes on Metal.

| Component | Version |
| --- | --- |
| rust-gpu / `spirv-std` / `spirv-builder` / `rustc_codegen_spirv` | `0.11.0` (released 2026-10-13) |
| Required nightly | `nightly-2026-08-15`, rustc `1.99.0-nightly (d453bdd8f 2026-08-14)` |
| Installed components | `rust-src`, `rustc-dev`, `llvm-tools` (component check passes) |
| wgpu | `30.0.2` (`spirv`, `wgsl` features) |
| naga | `30.0.2` (`spv-in`, `wgsl-out`) |
| Edition | 2024 |
| GPU used by the harness | Apple M5 Max, Metal, IntegratedGpu |
| rustup | 1.29.2 |

`rust-gpu` v0.11.0 pins `nightly-2026-08-15`, which happened to be installed
already (rustc 1.99.0-nightly). No toolchain installation was needed, but the
`rust-toolchain.toml` in this directory pins it for reproducibility. The build
does not need network access after the crates are fetched.

### wgpu 30 SPIR-V loading

`wgpu` 30.0.2 exposes `wgpu::ShaderSource::SpirV(Cow<[u32]>)` behind the
`spirv` feature (see `wgpu-30.0.2/src/api/shader_module.rs`), plus
`create_shader_module_passthrough` / `Features::SPIRV_SHADER_PASSTHROUGH`.
Those paths only work on backends that consume SPIR-V (Vulkan). The harness
therefore does:

* Vulkan backend: pass the SPIR-V words directly via `ShaderSource::SpirV`.
* Metal (this machine): parse SPIR-V with naga (`spv-in`) and emit WGSL
  (`wgsl-out`), then use `ShaderSource::Wgsl`. The generated WGSL is written to
  `target/mesher_gpu.wgsl` for inspection.

Both paths are implemented in `harness/src/main.rs`; only the Metal path was
executed here because no Vulkan adapter is present.

## Layout

```
gpu-meshing/
├── Cargo.toml
├── rust-toolchain.toml        # nightly-2026-08-15 + rustc-dev/llvm-tools
├── shared-mesh/               # no_std, dependency-free, host + spirv
│   └── src/lib.rs             # structs, encoding, culling/AO/light, sample data
├── mesher-gpu/                # shader crate, crate-type = ["lib"]
│   └── src/lib.rs             # #[spirv(compute(threads(64)))] entry point
└── harness/                   # host binary
    ├── build.rs               # spirv-builder -> SPIR-V + env!("mesher_gpu.spv")
    └── src/main.rs            # CPU reference, wgpu dispatch, comparison, timing
```

## Build and run

```sh
cd /Users/river/wgpu-mc-gpumeshing/gpu-meshing

# Hand-built sample: 46 faces after interior culling.
cargo run -p gpu-meshing-harness

# Dense stress case: 16x16x16 stone, 1536 boundary faces / 6144 vertices.
# --iters N repeats the dispatch (resetting counters) and reports per-section time.
cargo run --release -p gpu-meshing-harness -- --dense --iters 20
```

The first build compiles `rustc_codegen_spirv` and takes a few minutes. The
SPIR-V module is written under
`target/spirv-builder/spirv-unknown-spv1.5/release/.../out/mesher_gpu.spv`;
`harness/build.rs` also emits `cargo:rustc-env=mesher_gpu.spv=<path>`, so the
harness embeds it with `include_bytes!(env!("mesher_gpu.spv"))`.

### Why `spirv-unknown-spv1.5` instead of `vulkan1.2`?

The first attempt used `spirv-unknown-vulkan1.2`. Device-scope atomics for the
append counters then require the `VulkanMemoryModelDeviceScope` capability
under the VulkanKHR memory model. rust-gpu can emit that capability, but naga
30.0.2 rejects it (`UnsupportedCapability(VulkanMemoryModelDeviceScope)`), so
the Metal path cannot translate the module.

`spirv-unknown-spv1.5` uses the SPIR-V "simple" logical memory model, which naga
supports and which Vulkan can still load. If a Vulkan-only direct-passthrough
path is wanted later, build `vulkan1.2` and add
`.capability(Capability::VulkanMemoryModelDeviceScope)` to `SpirvBuilder`.

## Shared data model

`shared-mesh` is `no_std` and has no dependencies, so it compiles both for the
host and for `spirv-unknown-*`.

* `SectionInput`: fixed 256-entry palette, 4096 palette indices in the JNI
  section-feed order `(y << 8) | (z << 4) | x`, 4096 light words, palette length,
  and one biome tint colour. Light bytes from `section_feed.rs` are widened to
  `u32`.
* `ModelTable`: 32 models, 96 faces, 64 state mappings. `GpuFace` stores four
  vertices as `[i32; 12]` positions in 1/16 block units plus `[u32; 8]` UVs,
  normal code, tint index, sprite layer and cull direction. `GpuModel` stores
  `face_start`, `face_count` and the full-face `cull_mask` used by the CPU
  mesher's `(mesh.cull >> opposite(dir)) & 1` test.
* `Vertex` (host-facing): the engine's 16-byte layout (`[u8;3] position`,
  `normal_flags`, `[u16;2] uv`, `sprite_layer`, `light`, `ao`, `[u8;3] color`,
  padding). Buffer types avoid `u8`/`u16` because WGSL is not host-shareable
  with them; `pack_vertex_words` produces exactly the same 16 bytes as
  `Vertex::new(...).bytes()` as four little-endian `u32` words.
* `MeshSink`: reservation/write trait. The CPU sink appends to `Vec`s; the GPU
  sink uses `atomic_i_add` on the vertex/index counters. `mesh_block` (and
  `mesh_section` for the CPU) contains all culling, AO, light, tint and vertex
  encoding, so the kernel and reference execute the same code.

naga's regenerated WGSL has the same scalar layout (all members are `u32`/`i32`
scalars or arrays, alignment 4), so no padding mismatch was observed.

## Results

Sample (`cargo run`, debug):

```
CPU: 46 faces, 184 vertices, 276 indices
adapter: Apple M5 Max (Metal, IntegratedGpu)
SPIR-V binary: 29112 bytes
translated SPIR-V -> WGSL (87644 bytes)
GPU: 46 faces, 184 vertices, 276 indices (overflow=0)
RESULT: PASS - CPU and GPU meshes match.
```

Dense (`cargo run --release -- --dense --iters 20`):

```
CPU: 1536 faces, 6144 vertices, 9216 indices in 477.042µs
GPU: 1536 faces, 6144 vertices, 9216 indices (overflow=0)
GPU timing: 10.317291ms total for 50 iteration(s), 206.345µs/section (includes readback)
RESULT: PASS - CPU and GPU meshes match.
```

The harness compares face/vertex/index counts, the sorted vertex multiset,
the sorted per-face vertex-quad multiset, and the `[1,3,0,2,3,1]` index
topology. Exact ordering is not compared because atomics assign slots in a
non-deterministic order.

## Differences from the real CPU mesher

1. Solid layer only. Cutout/transparent layers are not produced.
2. Neighbour culling and AO/light only look inside the same 16^3 section.
   Out-of-section is treated as air/zero light, so boundary faces are emitted.
   The real provider can see the 3x3x3 neighbourhood.
3. AO/light implement the `model_mesh.any.is_empty()` full-cube branch of
   `bake_layers` (three occlusion samples + four light samples). Faces in the
   `any` list use `ao = 3` and light sampled at the block, matching the CPU
   fallback approximately.
4. A single section tint colour is used for every tinted face; the real path
   asks `get_block_color(pos + section_offset, tint_index)` per block.
5. Model geometry is pre-baked into 1/16 integer positions. Rotations/scales
   from `ModelMesh::bake` must be applied when building the GPU face table.
6. Fixed capacities: 256 palette entries, 32 models, 96 faces, 64 state
   mappings, 8192 output vertices (2048 faces), 12288 indices. Overflow sets a
   flag and stops emitting; there is no compaction/retry.
7. State-to-model resolution is a linear scan over at most 64 mappings.
8. The CPU reference iterates blocks 0..4096; the GPU runs one invocation per
   block and uses atomics, so output order differs.
9. `Vertex::new`'s u8 wraparound and 256-flag behaviour is reproduced exactly
   in `pack_vertex_words`.

## Integration work needed in the real engine

* Upload one `ModelTable` per asset reload. Build it from `BlockManager`'s
  `ModelMesh`s, mapping `BlockstateKey` (`block << 16 | augment`) to a model
  index. Raise the fixed limits (or switch to offset arrays) because vanilla
  models can exceed 32 models / 96 faces.
* Feed `SectionInput` from `section_feed.rs` (palette + 4096 indices + light
  bytes). Consider packing four light bytes per `u32` to cut bandwidth.
* Provide the 3x3x3 neighbourhood for boundary culling, AO and light. Either
  upload 27 palettes/lights or build an 18^3 padded scratch section.
* Emit three layers (solid/cutout/transparent), either with separate output
  buffers or a layer tag plus per-layer passes. Transparent sorting remains a
  separate problem.
* Use GPU-side allocation without readback: atomic append into a shared mesh
  buffer, then write indirect draw arguments on the GPU (or a prefix-sum pass
  for deterministic slots). The current readback is only for validation.
* Handle overflow with a two-pass/compaction design instead of stopping at a
  fixed capacity.
* Replace the single tint colour with per-block biome tint input.
* Add section origin/rebase when writing into the global mesh; the prototype
  stores section-local 0..256 positions.
* CI/toolchain: pin `nightly-2026-08-15` and install
  `rust-src,rustc-dev,llvm-tools`; `spirv-builder` builds
  `rustc_codegen_spirv` from source. Choose the SPIR-V target with the loading
  path in mind (universal/SPIR-V 1.5 for naga; Vulkan 1.2 + capability for
  passthrough).

## Performance caveats

These numbers are single-section latency, not engine throughput. Per-section
dispatch overhead and the readback dominate: GPU is not faster than the CPU on
one 1536-face section (about 206µs GPU vs 477µs release CPU in the run above;
expect run-to-run variance). A real integration would batch many sections per
submit and never synchronise/read back per section, which is where the GPU path
can win. Timestamp queries and a multi-section batch are the obvious next
measurements.
