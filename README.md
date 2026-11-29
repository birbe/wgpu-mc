# wgpu-mc — Minecraft Rendering Engine Built in Rust
<img align="right" src="media/logo.png" width="280" alt="">
<p>
<img alt="Static Badge" src="https://img.shields.io/badge/Discord_-5865F2?style=flat-square&logo=discord&logoColor=fff&link=https%3A%2F%2Fdiscord.gg%2FNTuK8bQ2hn">
<img alt="Static Badge" src="https://img.shields.io/badge/Matrix_-000?style=flat-square&logo=matrix&logoColor=fff&link=%20https%3A%2F%2Fmatrix.to%2F%23%2F%23wgpu-mc%3Amatrix.org">
</p>

> [!NOTE]  
> As of June 2026 this project is being reconnected to Minecraft 26.3's Renderpearl API.
> The engine owns terrain/texture/model rendering; the Java layer is a thin host adapter.
> Terrain uses `texture_2d_array` layers, not atlases.

**wgpu-mc** is a standalone [WebGPU](https://www.w3.org/TR/webgpu/) rendering engine written in Rust using the [`wgpu`](https://gpuweb.github.io/gpuweb/) crate. The project was started in late 2021 as a pet project to create a new rendering engine for Minecraft to replace the existing OpenGL renderer.

## Electrum — Rust-based Rendering Engine Mod for Minecraft

**Electrum** is a Fabric mod that uses Project Panama bindings to integrate wgpu(-mc) as a
Renderpearl backend. The backend adapter is in place, the engine has been reconnected for
terrain, and `F6` toggles between Minecraft's terrain path and the engine path. The next
milestone is a runtime terrain check, then texture-array paging/animation and GPU meshing
experiments.

### Screenshots in Minecraft using wgpu-mc as the terrain renderer (old)
<p>
  <img alt="" src="https://github.com/user-attachments/assets/031437b4-9001-404f-84a1-996660fa49b2" width="280">
  <img alt="" src="https://github.com/user-attachments/assets/16686221-a49a-4761-b4e1-fe81865b0449" width="280">
  <img alt="" src="https://github.com/user-attachments/assets/466264f5-3b05-4a5b-89b3-7cc379aacbae" width="280">
</p>