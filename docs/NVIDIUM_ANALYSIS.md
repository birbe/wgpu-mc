# Nvidium analysis and wgpu-mc mapping

Status: research note. No engine code is changed by this document.
Source studied: `MCRcortex/nvidium`, `dev` branch (Minecraft 26.3 / Sodium
backend, LGPL-3.0). Last reviewed 2026-12-05.

Nvidium is an alternate Sodium terrain renderer that uses NVIDIA OpenGL
extensions and mesh shaders to move almost the entire terrain pipeline onto the
GPU. The useful part for wgpu-mc is the architecture, not the NVIDIA-specific
implementation.

## 1. Data model

### Regions over sections

- A region is **8x4x8 sections** = 256 sections = **128x64x128 blocks**
  (`RegionManager` comment `//8x4x8`).
- Regions are allocated from a fixed pool, with a region metadata buffer and a
  contiguous section-metadata buffer per region.
- Each section has a **32-byte metadata record** (`SectionManager.SECTION_SIZE =
  32`) containing:
  - packed chunk/section position and the section's min/size,
  - an offset into the global terrain arena,
  - eight 16-bit quad ranges: six face directions, "unassigned", and
    translucent (`populateTasks` reads them as four `u32`s).
- The actual geometry lives in one sparse **quad arena** (`BufferArena`), not in
  per-section VBOs. One quad is four vertices.

### Packed vertex format

The Sodium-compatible compact vertex stores:

- quantized position,
- UV,
- light (sky + block),
- color/tint,
- a **mip flag** (`hasMipping`),
- an **alpha cutoff code** (0.0, 0.1, 0.5),
- texture layer information.

The fragment shader uses:

- `GL_NEAREST` magnification,
- `GL_NEAREST_MIPMAP_LINEAR` minification,
- `GL_TEXTURE_MAX_LOD = 4`,
- a per-primitive **negative LOD bias** (`-8` when the mip flag is off),
- `discard` when `colour.a < alphaCutoff`.

This is directly relevant to wgpu-mc's recent mip/alpha work: nearest texels,
linear between mips, max 4 mip levels, and cutout discard per face.

## 2. Task and mesh shader pipeline

Nvidium's terrain pass is task + mesh shaders:

- `terrain/task.glsl`
  - one task workgroup per section,
  - reject sections using an 8-bit visibility history,
  - emit `ceil(quadCount / 16)` mesh workgroups.
- `terrain/task_common.glsl` (`populateTasks`)
  - splits the section's quads into bins by **face direction**,
  - only emits bins that face the camera, based on the section position relative
    to the camera. For example, a section entirely to one side can skip its
    away-facing ranges.
  - builds a small binary-search table for the mesh shader.
- `terrain/mesh.glsl`
  - 16 quads per mesh invocation (`local_size_x = 16`),
  - loads 4 vertices per quad, transforms them, computes both triangles'
    screen-space bounds,
  - drops degenerate triangles,
  - uses **subgroup prefix sums** to compact the surviving vertices and
    primitives,
  - emits 0, 1, or 2 triangles per quad.

Drawing is one indirect mesh-task call over regions. The region task/raster
shader writes a per-region command record `(taskCount, sectionBase)` into an
indirect command buffer (`terrainCommandBuffer`). Translucency gets a second,
reverse-ordered command buffer. The main draw is
`glMultiDrawMeshTasksIndirectNV(0, regionCount, 0)`.

## 3. Occlusion and temporal visibility

This is the most important part for wgpu-mc's current popping/missing-chunk
problems.

Nvidium does **not** use a Hi-Z chain. It uses depth-tested AABB rasterization
and a temporal history:

1. Draw the **previous frame's** terrain command buffer first.
2. Run a **region** AABB depth-only pass with
   `NV_representative_fragment_test`.
3. Run a **section** AABB depth-only pass. The section raster mesh shader writes
   an 8-bit visibility byte per section:
   `sectionVisibility = (lastData << 1) | isVisibleThisFrame`.
4. Draw a **temporal pass** for sections whose history is `01` — visible this
   frame but not the previous one. `terrain/temporal_task.glsl` does exactly
   this (`(data & 3) == 1`).
5. A separate mesh shader downloads **one byte per region** asynchronously to
   the CPU for region bookkeeping and sorting. Per-section visibility never
   leaves the GPU.

The resulting contract is:

- the main draw is one frame behind,
- newly visible sections are added immediately by the temporal pass,
- sections that become hidden stay drawn one extra frame.

That means culling latency can never create a hole: the previous frame's
geometry is always present, and newly revealed geometry is patched in. This is
the opposite of a per-frame CPU "visible list" that can drop a section the first
time the cull says it is hidden.

`regionVisibilityTracker.computeVisibility` downloads only region bytes for
region management; the section bit history remains a GPU resource.

## 4. Translucency

Nvidium supports three levels:

- none,
- region/section sorting (`sorting/region_section_sorter.comp`),
- **per-quad sorting** inside the translucent mesh shader.

The per-quad path:

- 32 quads per mesh workgroup (`local_size_x = 32`),
- computes squared distance per quad,
- keeps the keys in shared memory,
- performs a small sorting pass and swaps quads in the terrain arena,
- emits the quads in back-to-front order,
- fills the translucent command buffer in reverse region order.

It is a localized, meshlet-sized sort, not a global face sort.

## 5. NVIDIA-specific pieces

These are not portable to wgpu and should not be copied literally:

- `NV_mesh_shader` (not `EXT_mesh_shader`),
- `NV_representative_fragment_test`,
- `NV_bindless_texture`,
- unified vertex/indirect/uniform memory (`NV_vertex_buffer_unified_memory`,
  `NV_uniform_buffer_unified_memory`),
- `NV_shader_buffer_load`, `NV_gpu_shader5`,
- fragment barycentrics (`NV_fragment_shader_barycentric`).

The architecture — regions, packed GPU metadata, task/mesh culling, temporal
visibility, per-direction bins — is portable.

## 6. Mesh shaders in wgpu, accurately

wgpu 30 does expose `Features::EXPERIMENTAL_MESH_SHADER`, and wgpu-hal advertises
it on Vulkan, DX12 and Metal. Important qualifications:

- **Naga/WGSL only compiles mesh shaders on Vulkan.** On Metal and DX12 you must
  use **passthrough shaders** (`Device::create_shader_module_passthrough` with
  `msl`, `hlsl`, `dxil`, or `spirv`).
- WGSL has no task/mesh shader stages. wgpu-mc's shader graph is WGSL + naga;
  mesh shaders cannot go through the current `WgslShader` path.
- `Device::create_mesh_pipeline` accepts a task stage and a mesh stage with
  passthrough modules. The passthrough entry-point list must carry the entry
  names (and workgroup sizes for compute-like stages).
- rust-gpu can emit `EXT_mesh_shader` SPIR-V (`#[spirv(task_ext)]`,
  `#[spirv(mesh_ext)]`), but wgpu-mc's graph does not load raw SPIR-V today, and
  Metal still needs MSL, not SPIR-V.

So a Nvidium-style mesh pipeline is practical as a **Vulkan-only** optional
backend with a separate shader toolchain (SPIR-V/Slang or rust-gpu). For macOS,
the portable path is compute culling plus indirect draws, not mesh tasks.

### Bindless correction

`NV_bindless_texture` is not a blocker. wgpu supports the equivalent patterns:

- **texture arrays** (`texture_2d_array` + layer index), which wgpu-mc already
  uses for the block atlas via `sprite_layer`, and
- **descriptor arrays** (`binding_array<T>` / `TextureBindingArray`) with the
  relevant array-indexing features when heterogeneous textures are required.

Nvidium's per-vertex texture handles map naturally to wgpu-mc's array layer
index for block sprites.

## 7. Mapping to wgpu-mc

### 7.1 Temporal visibility (highest priority)

Adopt Nvidium's contract before anything else:

- keep a per-section visibility history byte,
- draw the previous frame's visible set as the base,
- run the current-frame cull,
- draw only newly visible sections as a temporal pass,
- retain hidden sections for one extra frame.

This removes the class of bugs where a section disappears on a chunk update or at
an occluder edge. It also makes any CPU readback safe to lag by a frame, which
is useful until the indirect path is complete.

### 7.2 Regions

Add an 8x4x8 section region layer:

- region AABB culling first, then section culling,
- region command/metadata buffers,
- region-granularity visibility readback at most.

This matches `RegionManager` and keeps GPU work and command counts bounded.

### 7.3 Packed GPU section metadata

Add a GPU-resident section record analogous to Nvidium's 32-byte section:

- absolute section position,
- block bounds / min/size,
- per-layer and per-direction index ranges,
- vertex word base,
- visibility/flags.

This replaces the CPU `SectionStorage` walk and per-section push constants. It is
a prerequisite for stable indirect records and for the temporal scheme.

### 7.4 Metal-compatible fully indirect path

Since multi-draw mesh tasks is not available on Metal, use the same pattern as
the existing translucent pipeline:

1. GPU cull writes a compact list of visible section slots (frustum early-out +
   Hi-Z or AABB occlusion).
2. A compute compaction pass copies visible vertices/indices into contiguous
   buffers, remaps indices, writes per-vertex section positions, and builds a
   `DrawIndexedIndirectArgs` record (`index_count` via atomics).
3. Issue **one `draw_indexed_indirect` per layer**.
4. The depth prepass consumes the previous frame's compact solid buffer.

This gives one draw per layer, no per-section CPU draws, and no per-section
readback. It is the portable equivalent of Nvidium's region command buffer.

On Vulkan only, an optional task/mesh backend can later replace the compaction
with `create_mesh_pipeline` + passthrough SPIR-V.

### 7.5 Per-direction face bins

Store the mesher's output grouped by six face directions (plus cutout and
translucent). Skip entire bins based on `sectionPos - cameraSection`, exactly as
`populateTasks` does. This is cheap and works in compute/vertex paths as well as
mesh shaders.

### 7.6 Per-quad culling

Nvidium's mesh shader drops degenerate/offscreen triangles and compacts with
subgroup prefix sums. In a portable compute path, the equivalent is:

- a per-face screen-bounds check before emitting,
- or rely on the rasterizer and spend the effort on per-direction bins first.

Per-quad culling is a smaller win than region/visibility management.

### 7.7 Mip and alpha details

Adopt the per-face parts of Nvidium's vertex format:

- a mip-enable flag per face,
- an alpha-cutoff code per face,
- `discard` when alpha is below the cutoff in the cutout/terrain shader,
- the existing `NEAREST` mag / `NEAREST_MIPMAP_LINEAR` min / max LOD 4 behavior.

wgpu-mc's recent mip changes already match the sampler and mip depth; the missing
pieces are per-face flags and cutout discard (which should also fix sparkly
leaves and dark cutout fringes).

### 7.8 Translucency

Keep the global GPU radix face sort, because it is more correct than Nvidium's
meshlet-local sort, but consider a hybrid:

- sort regions/sections first on the GPU to get a coarse back-to-front order,
- run the existing radix sort within that order,
- issue one indirect draw.

Nvidium's per-quad meshlet sort is useful only if the global sort becomes a
bottleneck.

## 8. Suggested implementation order for wgpu-mc

1. Temporal visibility history + previous-frame base + newly-visible pass.
2. Region metadata and GPU section records.
3. Compute cull + compaction + single `draw_indexed_indirect` per layer.
4. Per-direction face bins.
5. Cutout alpha discard and per-face mip/alpha flags.
6. Optional Vulkan-only mesh-shader backend using passthrough SPIR-V.

## 9. Key takeaway

Nvidium's value is not "mesh shaders" alone. It is the combination of:

- region/section metadata on the GPU,
- a previous-frame draw plus a temporal newly-visible pass,
- an 8-frame visibility history,
- per-direction bins and per-quad culling,
- packed per-face mip/alpha data.

All of those except the NV-specific shader stages map cleanly to wgpu-mc. On
Metal, the indirect-draw compaction path is the correct equivalent of Nvidium's
multi-draw mesh-task command buffers.
