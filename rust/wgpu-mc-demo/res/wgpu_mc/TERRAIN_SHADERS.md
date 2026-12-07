# Terrain shader notes (proof-of-concept)

This is a short, from-memory summary of what Minecraft passes into its terrain
shaders, and how the demo maps those ideas onto the engine's packed mesh
vertices. It is intentionally approximate: the goal is a foundation for
authoring shaders, not a byte-exact reproduction of vanilla.

## Per-vertex / per-face data

Vanilla's terrain vertex format carries roughly:

- **Position** in chunk-section-relative blocks. The demo/engine stores it in
  1/16-block fixed point relative to the section, with the section origin
  supplied separately.
- **Normal / face direction**, used for the directional shade table
  (`up = 1.0`, `down = 0.5`, north/south = `0.8`, east/west = `0.6`). The
  engine packs a normal code into bits 8..10 of the per-quad AO word.
- **UV / sprite** selecting a block texture (vanilla uses an atlas; wgpu-mc
  uses one layer per sprite in a 64x64 texture array, so the fragment shader
  scales the sprite-pixel UV by `1/64`).
- **Tint / colour**: biome grass/foliage/water tint, or a white tint for
  untinted blocks. The demo resolves the block name and a biome category on
  the CPU and packs `0x00RRGGBB` into the vertex word.
- **Lightmap UV**: two 0..15 nibbles (block light and sky light), turned into
  a coordinate in a 16x16 lightmap. The engine's mesh stage emits
  `(nibble + 0.5) / 16` and the fragment shader samples the lightmap there.
- **Ambient occlusion**: four corner values (0..3) per quad. Vanilla
  interpolates them across the quad; the engine packs each corner into two
  bits of the AO word and emits a per-corner UV for bilinear interpolation.
- **Fog**: vanilla computes fog colour/density from the dimension and camera
  distance in the shader. The demo currently has no fog pass.
- **Overlay / hurt / enchant glints** and other secondary layers are separate
  draw state in vanilla and are not implemented here.

## Uniform / environment data

- Model, view and projection matrices (the demo supplies
  `@mat4_model`, `@mat4_view`, `@mat4_perspective`).
- Camera position and section origin, for fog and for section-relative
  positions.
- Time of day / sun angle, which drives sky colour and sky-light intensity.
  The demo regenerates the 16x16 lightmap on the CPU when its time-of-day
  slider moves.
- Dimension effects: sky/fog colour, ambient light and whether sky light is
  relevant. The demo picks an overworld day/night curve, a dark red nether
  ambient, or a cold end ambient.
- Fog start/end and fog colour. Not currently used by the demo shader.

## Lightmap

Modern Minecraft has no lightmap PNG in the client resources. `LightTexture`
bakes a 16x16 RGBA texture where X is block light, Y is sky light. The demo
reproduces that with `src/lightmap.rs`: vanilla's brightness table,
per-dimension sky/ambient values, and warm torch vs. tinted sky colour.

## Bind groups in this demo

The engine reserves group 0 for its task/mesh intrinsics. The demo's
`graph_viewer.yaml` declares group 1:

```text
0 block texture array
1 block sampler
2 16x16 lightmap
3 lightmap sampler
```

## Deliberately not implemented

- No sky, sun, moon, stars, clouds or fog.
- No shadow maps; lighting is the stored block/sky light plus AO/face shade.
- No translucent water/glass pass (only solid + cutout terrain).
- No entities.
- Biome tint is a compact category table, not the full vanilla biome registry
  or climate-based colormap interpolation.
- The Slang task/mesh shaders are compiled at build time, so the reload button
  rebuilds the render graph and WGSL fragment shaders but cannot recompile
  task/mesh stages.
