# wgpu-mc handoff / current status

## Snapshot

- Repository: `/home/debian/wgpu-mc`
- Branch: `update/mc-26.3-wgpu30`
- Remote: `git@github.com:birbe/wgpu-mc.git`
- Latest pushed commit: `7556a3a bridge: compile host pipelines from a generic JSON spec`
- Working tree: clean
- Minecraft: `26.3`
- wgpu: `30.0.2`
- naga: `30`
- Fabric Loom: `1.17.21`
- Gradle: `9.6`
- JDK: 25

## Project direction

wgpu-mc must remain an independent Minecraft-shaped renderer written in Rust.
Minecraft is a host during the transition, not the owner of the engine design.

Near-term integration is step A:

1. Minecraft creates the main pass and owns the GUI/other host passes.
2. The Rust engine records its terrain into Minecraft's pass.
3. F6 toggles between vanilla terrain and engine terrain.
4. Java remains responsible for Minecraft GUI command generation.
5. Entities, sky, and full frame ownership come later.

Important decisions already made:

- Naga is used for shader validation/conversion.
- Push constants are named structs in the manifest, raw bytes at the ABI.
- Bulk data is pushed Java -> Rust; no per-face/per-block Java callbacks.
- Terrain uses fixed 64x64 `texture_2d_array` layers, max 2048 layers.
- The block manager is frozen after registry bake.
- The scene is single-owner; the chunk queue uses `crossbeam_channel`.
- The texture map is frozen with `OnceLock`.
- GPU meshing remains isolated on `experiment/gpu-meshing` and must not be merged.
- Do not delete engine pieces without explicit approval.

## Stable state

### Builds

```text
cargo check --workspace                         PASS
./gradlew :wgpu-mc-fabric:compileJava            PASS
```

### Standalone terrain viewer

`wgpu-mc-demo` is now a real offscreen terrain viewer, not the old GLSL scratchpad.

It:

- loads real `minecraft:grass_block`, `minecraft:dirt`, and
  `minecraft:stone` blockstates/models/textures from `res/assets`,
- generates a 16x16 heightmap,
- bakes with the real CPU mesher and real model winding/cull flags,
- uploads through the real texture arrays and scene chunk buffer,
- renders through the real terrain `RenderGraph`,
- writes `terrain_viewer.png`.

Verified output:

```text
baked 1 section(s), 1510 quads
wrote terrain_viewer.png (61666 lit pixels)
```

Grass side overlays were fixed by using `depth_compare: LessEqual`; the base face
was writing depth first and rejecting the coplanar tinted overlay.

Run:

```bash
cd /home/debian/wgpu-mc/rust
cargo run -p wgpu-mc-demo
```

On the Linux ARM VM, Vulkan/Venus needs:

```bash
sg render -c 'cd /home/debian/wgpu-mc/rust && \
  WGPU_BACKEND=vulkan \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/virtio_icd.json \
  cargo run -p wgpu-mc-demo'
```

Venus renders the frame but currently aborts during teardown
(`MESA-VIRTIO: vn_ring_submit abort on fatal`). The frame is written first.

### Minecraft bridge

Implemented and compiling:

- Renderpearl backend adapter for devices, surfaces, command encoders,
  render passes, pipelines, buffers, textures, samplers, blit/present.
- `create_device`, `WmRenderer`, scene creation, resize, matrix upload.
- Block registry capture after bootstrap without mixing into the `Registry`
  interface.
- Bulk block registry bake in Rust.
- `SectionCompilerMixin` feeds section palette/indices/light through one JNI
  critical payload.
- Chunk updates drain before terrain recording.
- `LevelRendererMixin` uploads matrices and takes over solid terrain on F6.
- Engine terrain can record into Minecraft's main pass.
- Legacy Blaze3D JNI/Java paths, old atlases, `WmArena`, stale mixins, and the
  old access widener were removed.

### Host pipeline path

The current host pipeline path is the important recent work.

- `FrontendGpuDeviceMixin` captures the original
  `RenderPipeline` + `ShaderSource` at
  `FrontendGpuDevice.compilePipeline(...)`.
- `RenderPipelineCapture` stores it by pipeline name.
- `WgpuBackendRenderPipeline` emits a JSON pipeline description.
- `rp.rs` parses the JSON with `serde_json`.
- Source shaders go through the existing GLSL sampler shim.
- SPIR-V shaders are fed directly to wgpu.
- Direct SPIR-V layouts are set-aware.
- Source GLSL layouts are flattened to one bind group because the GLSL shim
  currently only supports one set.
- Texture dimensions are reflected from SPIR-V, including cube samplers.
- Missing uniforms get fallback resources instead of panicking.
- `Rgba32Float` blending, `isamplerBuffer`, and similar optional pipelines are
  skipped rather than killing the client.

This replaced the previous binary pipeline spec, which had lost Renderpearl's
per-set bind group metadata and shader defines.

Relevant files:

- `fabric/src/main/java/dev/birb/wgpu/backend/WgpuBackendRenderPipeline.java`
- `fabric/src/main/java/dev/birb/wgpu/helper/RenderPipelineCapture.java`
- `fabric/src/main/java/dev/birb/wgpu/mixin/core/FrontendGpuDeviceMixin.java`
- `rust/wgpu-mc-jni/src/rp.rs`
- `rust/wgpu-mc-jni/Cargo.toml`

The old binary pipeline parser still exists inside `rp.rs` as a fallback but is
no longer used by the Java bridge. It should be deleted after the JSON path is
validated on macOS.

## Recent commits

```text
7556a3a bridge: compile host pipelines from a generic JSON spec
4bee8a7 bridge: feed Renderpearl SPIR-V straight to wgpu
7d80518 bridge: prefer SPIR-V, fall back to embedded GLSL only when needed
a39310a shim: do not panic on uniforms without a backend binding
7a6794d bridge: use byteorder, resolve shipped GLSL, and survive optional pipelines
a92fbe9 bridge: remove duplicate pipelines key from graph.yaml
a093e99 fabric: update the graphics-backend redirect descriptor for Renderpearl
44a9e26 fabric: capture block registry without mixing into the Registry interface
952adce terrain: let coplanar overlay faces pass the depth test
83682ba demo: bake real Minecraft block models instead of a hand-built cube
ecd1b8d demo: turn the smoke test into a standalone offscreen terrain viewer
046480e docs: add the GPU meshing experiment report
```

## What is verified

- Rust workspace compiles.
- Fabric Java compiles.
- The standalone terrain viewer renders correctly on llvmpipe and Venus.
- Real model baking, texture arrays, culling, and grass tint work in the viewer.
- The Minecraft client can start far enough to create a wgpu device and window
  on Linux ARM (Xvfb + lavapipe).
- The client stayed alive through a 50-second run.
- No GUI pipeline failure appeared in the last run.
- Host pipeline JSON parsing and compilation work for the core GUI path.

## What is not verified

- A visually confirmed Minecraft title screen / GUI.
- A live F6 terrain frame inside Minecraft.
- Matrices, section placement, depth compatibility, and section feed in-game.
- Entity rendering.
- Cutout/translucent terrain takeover.
- Real biome tint.
- Texture-array animation/paging.
- The Mac/Metal path at all.

A title-screen screenshot attempt under Xvfb was black because it was captured
while the client was still building/loading pipelines. Do not treat that as proof
that the GUI path is broken.

## Known remaining failures

### Optional / device-specific

- OIT pipelines using `Rgba32Float` blending fail on llvmpipe:
  `Format Rgba32Float is not blendable`.
  Metal/Windows may support this; do not use llvmpipe behavior to judge the Mac.
- Cloud/OIT shaders using `isamplerBuffer` / `SampledBuffer` fail in naga's
  GLSL frontend.
- Some OIT shaders still see `targetCount` unresolved in the GLSL fallback.
- Pipelines with more than 8 bind groups are skipped.
- `panorama` previously failed with a cube-vs-D2 view mismatch; the latest JSON
  path now carries reflected dimensions, but this is not visually validated.

### Not yet fixed

- `failed to load shader for pipeline terrain` still appears in some runs.
  Investigate before expecting F6 terrain.
- Full block registry bake happens early; many 26.3 blockstates can be reported
  missing because the resource manager is not fully available at that point.
- Section feed currently sends only the center 16^3 section. Neighbors are air for
  culling/light, so chunk borders are wrong.
- Biome tint is a placeholder constant green.
- Engine terrain path only takes over the solid layer. Cutout/translucent terrain
  is not fully handled.
- The engine terrain shader uses `var<immediate>`; GL lacks immediates. A
  no-immediate/uniform fallback is needed for GL compatibility.
- The old binary pipeline parser and several unused helper paths remain in
  `rp.rs`.

## macOS port checklist

This is the highest-priority next task on a Mac.

### 1. Backend selection

`rust/wgpu-mc-jni/src/device.rs` currently hardcodes:

```rust
backends: wgpu::Backends::VULKAN,
```

Change to platform-aware selection:

- macOS: `wgpu::Backends::METAL`
- Windows/Linux: Vulkan as before, or `Backends::from_env()`

Consider:

```rust
let backends = if cfg!(target_os = "macos") {
    wgpu::Backends::METAL
} else {
    wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN)
};
```

### 2. Required features

`create_device` currently requires:

```rust
DEPTH_CLIP_CONTROL | IMMEDIATES | CLEAR_TEXTURE
```

Metal may not support `IMMEDIATES`. Intersect requested features with the
adapter's supported features, and provide a no-immediate terrain shader/uniform
fallback. Do not blindly unwrap adapter/device creation on Mac; log and degrade.

### 3. Surface creation

`WgpuSurface.java` supports X11/Win32 and throws for Wayland. There is no Cocoa
path.

Add:

- SDL Cocoa window property (`SDL_PROP_WINDOW_COCOA_WINDOW_POINTER` or the
  equivalent SDL3 property).
- A Rust `create_surface` macOS branch using
  `raw_window_handle::AppKitWindowHandle` / NSView.
- Keep X11/Win32 behavior unchanged.

`WgpuBackend.createWindow` currently uses:

```java
SDLVideo.SDL_WINDOW_VULKAN | flags
```

On macOS use `SDL_WINDOW_METAL` and create the Metal-compatible window surface.

### 4. Surface format

`configure_surface` hardcodes `Bgra8Unorm`. Query
`surface.get_capabilities(&adapter).formats` and select a supported format,
preferring `Bgra8Unorm`/`Bgra8UnormSrgb` as appropriate. Do the same for alpha
mode/present mode.

### 5. Native library build

Build `wgpu_mc_jni` for the Mac target:

```bash
rustup target add aarch64-apple-darwin
cargo build --release --target aarch64-apple-darwin -p wgpu-mc-jni
```

Place the resulting dylib where Fabric expects the native library, or adjust
the Gradle native packaging for macOS.

### 6. Run

```bash
./gradlew :wgpu-mc-fabric:runClient
```

Expect first failures around Metal surface creation/format/features. Fix those
before touching terrain.

## Minecraft terrain integration next steps

After the Mac GUI path is alive:

1. Verify the title screen and GUI are visually correct.
2. Verify no `failed to load shader for pipeline terrain` error.
3. Enter a world, press F6, and inspect:
   - projection/view matrices
   - section origin/immediate value
   - depth format compatibility
   - texture array layers
   - culling and light
4. Feed the full 3x3x3 section neighborhood plus real light/biome tint.
5. Add cutout and translucent terrain layers.
6. Revisit entities.

## Useful commands

```bash
cd /home/debian/wgpu-mc

# Rust
cd rust
cargo check --workspace
cargo run -p wgpu-mc-demo

# Java / Minecraft
cd ..
./gradlew :wgpu-mc-fabric:compileJava
./gradlew runClient

# Linux headless validation
xvfb-run -a -s '-screen 0 1280x720x24' \
  env VK_DRIVER_FILES=/tmp/lvp_icd.json \
  ./gradlew --no-daemon runClient --console=plain
```

Lavapipe ICD on this VM:

```bash
cp /usr/share/vulkan/icd.d/lvp_icd.json.distrib /tmp/lvp_icd.json
```

Venus on this VM:

```bash
sg render -c 'cd /home/debian/wgpu-mc && \
  timeout 35s xvfb-run -a -s "-screen 0 1280x720x24" \
  env VK_DRIVER_FILES=/usr/share/vulkan/icd.d/virtio_icd.json \
  ./gradlew --no-daemon runClient --console=plain'
```

## GPU meshing experiment

Branch: `experiment/gpu-meshing`
Worktree: `/home/debian/wgpu-mc-gpu-meshing`
Latest commit: `3c38ea8`

Do not merge. It is a separate experiment. It passed tests on llvmpipe
(6144 quads / 36,864 vertices for a 32^3 cube) but aborts on Venus at
`queue.submit` with `MESA-VIRTIO: vn_ring_submit abort on fatal`.

## SSH

The agent setup on the Linux VM is stored in `~/.ssh/agent.env` and sourced from
`~/.bashrc`. If a shell lacks `SSH_AUTH_SOCK`, run:

```bash
source ~/.ssh/agent.env
```

The Mac agent will need its own SSH key/agent setup.
