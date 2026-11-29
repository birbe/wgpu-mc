# Engine audit (26.3 transition)

Read-only audit performed during the 26.3 / wgpu 30 migration. This is a snapshot;
later entries note what has been fixed.

## Executive summary

- The engine is structurally worth keeping; the Minecraft bridge was the part that
  was stubbed out.
- The highest-value work was correctness and ownership, not more concurrency.
- Atlases were removed in favour of fixed-size texture arrays.
- The block manager is now frozen after bake; the section path no longer takes a
  block-manager lock.
- `WmArena` was removed.
- Legacy Blaze3D JNI and Java paths were deleted from the active tree.
- Terrain vertices are now an explicit 16-byte struct with a sprite layer.
- Concurrency should move toward a single-owner frame thread with immutable
  `Arc<BlockManager>`/`Arc<TextureSet>` snapshots, and a bounded mesh-result queue.

## Correctness/blocking findings and status

| Finding | Status |
|---|---|
| Renderpearl pipeline/pass spec had an extra reserved `u16` that Rust did not read | Fixed |
| Pipeline uniform names were missing from the Java spec | Fixed |
| GLSL shim passed an empty vertex-input map | Fixed by using a uniform-only annotator |
| No terrain pipeline in `graph.yaml` | Fixed (terrain entry added; runtime to verify) |
| Section feed and chunk-update drain missing | Added via `SectionCompilerMixin`, one critical payload, and `render_engine_into_pass` |
| Blockstate variant order came from a `HashMap`, so the same block could bake a different model between runs | Fixed by sorting variants before assigning `augment` indices |
| `CLASSLOADER` / `WgpuResourceProvider` missing | Fixed |
| Matrices stored but never uploaded | Fixed for `setMatrix`; host camera hook still needed |
| Atlas upload row pitch and `uv_map` clear bug | Atlas removed outright |
| `WmArena` grow bug / unnecessary unsafe | Removed |
| 100 MB chunk buffer, unused indirect buffer | Still present; next cleanup |
| Entity path duplicated/dead | `EntityManager` removed; `Scene.entity_instances` remains for the later milestone |

## Concurrency findings

- Atlas had five `RwLock`s; removed with the atlas.
- `block_manager: RwLock` was held across model generation and section meshing;
  replaced with `ArcSwap<Option<Arc<BlockManager>>>` frozen after registry bake.
- `Mutex<Receiver>` for chunk updates remains; replace with a render-thread-owned
  receiver or bounded mailbox.
- `Scene.section_storage`, camera position, depth texture, and entity instances are
  now plain frame-thread state. Only the sky/effects snapshots remain atomic.
- `TextureManager.textures` still has one `RwLock`; can freeze into an immutable
  `Arc<TextureSet>` after load.
- Benchmark before adding worker threads; the current access pattern is mostly
  single-writer.

## Atlas replacement

Done:
- `TextureArray` with `texture_2d_array`, fixed 64×64 layers, 2048 layers.
- Sprite lookup by `ResourcePath`, local UVs, layer index in the vertex.
- Terrain shader samples the array layer.
- `guillotiere` and atlas code removed.

Remaining:
- Paging/grouping for large packs.
- Per-layer mipmaps.
- Animated sprites and frame selection.
- Entity texture arrays once entities return.

## Module/cleanup notes

- `render/graph.rs` still mixes graph, resource, and pass concerns; split later.
- `mc/chunk.rs` and `mc/block.rs` still carry both world data and meshing; split
  into `world`, `terrain`, and `entity` modules.
- `preprocessing.rs` still contains old visitors; keep only what `shader_shim` uses.
- `wgpu-mc-demo` is now a standalone offscreen terrain viewer. It loads real
  vanilla blockstates/models/textures, bakes a heightmap section, records the
  real terrain draw, and writes `terrain_viewer.png`.
- Unused dependencies were pruned from `wgpu-mc`.

## Next cleanup sequence

1. Hook 26.3 camera/projection state into `WgpuNative.setMatrix`.
2. Finish the single-owner migration (Scene is now plain; the chunk queue and texture map are lock-free).
3. Freeze `TextureManager` into an immutable `Arc<TextureSet>` (the map is `OnceLock`; the arrays still have a builder mutex).
4. Split terrain vertices into separate position/UV/light streams.
5. Replace the 100 MB chunk buffer with a measured growable/segmented strategy.
6. Split `graph.rs`/`chunk.rs`/`block.rs` into the target module layout.
7. Revisit entity rendering.
