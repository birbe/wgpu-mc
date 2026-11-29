# Terrain viewer / demo crate

This is the standalone, Minecraft-free way to exercise the wgpu-mc engine.

## What it does

- creates a headless wgpu device,
- initialises the engine and texture arrays,
- builds two synthetic block materials and a 16x16 heightmap,
- bakes the section with the real CPU section mesher,
- uploads it through the scene chunk buffer,
- renders one offscreen frame with the real terrain render graph,
- writes `terrain_viewer.png` and prints the non-sky pixel count.

It does not need Minecraft, a display, or the JNI bridge.

## Run

```bash
cd rust/wgpu-mc-demo
cargo +nightly run -p wgpu-mc-demo
```

Output is written to `rust/terrain_viewer.png` when run from `rust/`.

On the VM, Vulkan/Venus requires the render group:

```bash
sg render -c 'cd rust && WGPU_BACKEND=vulkan \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/virtio_icd.json \
  cargo run -p wgpu-mc-demo'
```

Venus renders the frame successfully but currently aborts during teardown
(`MESA-VIRTIO: vn_ring_submit abort on fatal`). The PNG is still written.
