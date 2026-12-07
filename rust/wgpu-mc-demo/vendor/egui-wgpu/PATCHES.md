# Vendored egui-wgpu 0.38.0 (wgpu 31 compatibility)

Upstream `egui-wgpu` 0.38.0 depends on `wgpu = "30.0"`. The engine in this
workspace uses wgpu 31, and the two crate versions are semver-incompatible, so
upstream `egui-wgpu` cannot be used with the engine's device/queue/surface.

This directory is the released `egui-wgpu-0.38.0` crate source with only the
following mechanical changes:

1. `Cargo.toml`: `wgpu` dependency `30.0` -> `31.0`.
2. `src/renderer.rs`: `TextureFormat::is_srgb()` -> `TextureFormat::has_srgb_suffix()`
   (renamed in wgpu 31).
3. `src/renderer.rs`: add `texture_binding_view_dimension: None` to the
   `wgpu::TextureDescriptor` (new field in wgpu 31).

No rendering logic was changed. It is consumed with `default-features =
false`; the `capture`, `winit` and web features are unused by the demo.

Licensed under MIT OR Apache-2.0; see `LICENSE-APACHE` and `LICENSE-MIT`.
