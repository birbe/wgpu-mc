# Renderer GPU meshing

`WmRenderer::mesher` owns a `Mesher` facade with a replaceable `BlockMesher`
backend. The default backend is `GpuBlockMesher`. The old CPU traversal in
`mc/chunk.rs` has been removed; both the GPU kernel and a future CPU backend can
use the generic `mesh_block` / `mesh_block_tinted` algorithm in `mesher.rs`.

## Resource registration

`BlockManager` stores blocks and variants in vectors. `block_index(name)` is a
registration-time lookup; chunk meshing addresses blocks and variants by index.
`MinecraftState::set_block_manager` prepares immutable `BlockModels` arrays and
publishes a complete resource generation. Resolve multipart variants before
calling it. The JNI registry and standalone viewer use this path.

Each state resolves to a dense model ID (model index + 1). Zero is air, even
when a real engine block has packed key zero. GPU models and faces use separate
runtime-sized storage arrays, avoiding the harness's fixed model/state table
limits and its linear state-mapping scan. Section inputs support direct model
IDs, including sections containing more than 256 different states.

The JNI global state registry is also a dense vector. Its read guard spans
section capture, preventing a resource reload from mixing state keys from one
generation with models from another. Air, cave air and void air are explicit
empty states. Multipart textures are uploaded after all registered variants
have been resolved.

## Chunk updates

1. `bake_section` delegates to `Mesher::mesh_section`, which captures the owned
   section, its one-block halo, light and per-block/per-tint colours. The provider
   can then be dropped, including releasing JNI critical array regions.
2. Each frame, `submit_chunk_updates` coalesces queued updates by position and
   starts up to eight in-flight GPU batches of sixteen sections. The GPU consumes
   the compact 18x18x18 interleaved `(state, light)` halo (46 KiB per section)
   rather than a 3x3x3 grid of full `SectionInput`s. A count pass determines exact
   output sizes for solid, cutout and transparent layers. Only 48 bytes of counts
   per job are mapped asynchronously.
3. A later frame allocates exact device output buffers and dispatches emission.
   Vertices and indices are copied directly into the scene's existing allocator
   ranges, using one command encoder for all sections installed that frame. There
   is no vertex/index readback in the rendering path.

`SectionStorage` keeps sections eight chunks beyond the visible radius before
freeing their ranges. Minecraft does not recompile a section merely because it
re-enters the renderer's draw range, so trimming at the render radius made chunks
disappear until the player left the area entirely. A completed resource reload
also marks the loaded world dirty once, because it publishes a new block-manager
generation that old section captures cannot use.

Newer updates supersede older results at the same position. Resource changes
invalidate old jobs. Clearing the world calls `Mesher::clear`; generation tags
also reject captures that overlap that reset. Empty updates release previous
section geometry.

Interactive callers should continue calling `submit_chunk_updates` every frame.
Offline callers can use `finish_chunk_updates` to explicitly wait for all work.
The standalone viewer uses that blocking helper before rendering its image.

`Mesher::with_block_mesher` accepts another backend; pass it to
`WmRenderer::with_mesher` to select that backend at construction. `MeshGeometry` supports
both device buffers and CPU `BakedLayer` bytes; allocation and scene installation
stay shared. A CPU implementation can consume `ChunkMeshInput::sections`,
`ChunkMeshInput::tints` and `BlockModels` with the shared algorithm.

## Build and validation

The Rust workspace and CI use rust-gpu 0.11's required
`nightly-2026-08-15`, including `rust-src`, `rustc-dev` and `llvm-tools`.
The engine build script compiles `rust/mesher-gpu` and embeds the resulting
SPIR-V. Naga translates it to WGSL for portability, including Metal. The legacy
`gpu-meshing` harness is a separate workspace and is not part of this build.

From `rust/`:

```sh
cargo check --workspace
```

`wgpu-mc/src/mesher.rs` now owns both the packed data model/algorithm and the
renderer facade. `mesher-gpu` includes that same file as its `shared_mesh`
module, with `mesher_shared_only` removing the renderer-only half during the
SPIR-V build.

The inherited packed face representation still quantizes positions to 1/16 of
a block and clamps positions to the block bounds; it has 12-bit sprite layers,
rectangular UVs and seven tint indices. This integration does not expand that
format. Cross-section culling and corner lighting use the JNI payload's real
18x18x18 halo, including neighbour light and per-block biome tint colours. The
existing render graph's choice of render layers is unchanged; cutout and
translucent pipelines and translucency sorting remain future work.
