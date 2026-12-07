//! Vanilla-style 16x16 lightmap generation.
//!
//! Modern Minecraft does not ship a lightmap PNG: `LightTexture` bakes a
//! 16x16 (block-light x sky-light) texture every frame from the brightness
//! table, the dimension's ambient light and the sky colour. This module does
//! the same thing on the CPU so the terrain fragment shader can sample a real
//! lightmap with group 1 binding 2/3, matching the engine's expected layout.

use std::f32::consts::TAU;

use wgpu_mc::Gpu;
use wgpu_mc::texture::TextureAndView;
use wgpu_mc::wgpu;

use crate::world::Dimension;

const LIGHTMAP_SIZE: u32 = 16;

/// Per-time-of-day environment values shared by the lightmap and the HUD.
#[derive(Clone, Copy, Debug)]
pub struct Environment {
    /// Multiplier applied to the sky-light contribution (0.20 at night .. 1.0
    /// at noon).
    pub sky_brightness: f32,
    /// Colour of the sky-light contribution.
    pub sky_color: [f32; 3],
    /// Colour of the block-light (torch/lava/glowstone) contribution.
    pub block_color: [f32; 3],
    /// Ambient light added in dimensions without a sky (the nether).
    pub ambient: [f32; 3],
}

pub fn environment(time_of_day: f32, dimension: Dimension) -> Environment {
    let time = time_of_day.rem_euclid(24000.0);
    // Minecraft time 0 = sunrise, 6000 = noon, 12000 = sunset,
    // 18000 = midnight.
    let sun_height = (TAU * time / 24000.0).sin();
    let daylight = smoothstep(-0.20, 0.45, sun_height);
    let twilight = (1.0 - (sun_height.abs() / 0.35).min(1.0)) * daylight;

    let day_color = [1.0, 0.98, 0.93];
    let night_color = [0.42, 0.52, 0.82];
    let sunset_color = [1.0, 0.58, 0.32];

    let mut sky_color = mix3(night_color, day_color, daylight);
    sky_color = mix3(sky_color, sunset_color, twilight * 0.55);

    match dimension {
        Dimension::Overworld => Environment {
            sky_brightness: 0.20 + 0.80 * daylight,
            sky_color,
            block_color: [1.0, 0.88, 0.68],
            ambient: [0.0; 3],
        },
        // The nether has no sky light; vanilla's dimension effects add a
        // dark red ambient floor.
        Dimension::Nether => Environment {
            sky_brightness: 0.0,
            sky_color: [0.0; 3],
            block_color: [1.0, 0.72, 0.48],
            ambient: [0.13, 0.035, 0.02],
        },
        // The end has sky light but a cold, pale ambient colour and no day
        // cycle.
        Dimension::End => Environment {
            sky_brightness: 0.55,
            sky_color: [0.72, 0.76, 0.86],
            block_color: [1.0, 0.86, 0.74],
            ambient: [0.06, 0.05, 0.09],
        },
    }
}

/// Vanilla's `LightTexture.generateLightBrightnessTable`.
fn brightness(level: u8) -> f32 {
    let level = (level & 15) as f32 / 15.0;
    let inverse = 1.0 - level;
    (1.0 - inverse) / (inverse * 3.0 + 1.0) * 0.96 + 0.03
}

/// Build (or rebuild) the 16x16 lightmap. X is block light, Y is sky light,
/// both in the engine's nibble order.
pub fn create(gpu: &Gpu, time_of_day: f32, dimension: Dimension) -> TextureAndView {
    let env = environment(time_of_day, dimension);
    let mut pixels = vec![0u8; (LIGHTMAP_SIZE * LIGHTMAP_SIZE * 4) as usize];
    for sky in 0..16u8 {
        for block in 0..16u8 {
            let block_brightness = brightness(block);
            let sky_brightness = brightness(sky) * env.sky_brightness;
            let chosen = block_brightness.max(sky_brightness);
            let total = block_brightness + sky_brightness;

            let color = if total > 1e-5 {
                // Weight each contribution by its own brightness, so torch
                // light stays warm and sky light keeps the time-of-day tint.
                let block_weight = block_brightness / total;
                let sky_weight = sky_brightness / total;
                [
                    env.sky_color[0] * sky_weight + env.block_color[0] * block_weight,
                    env.sky_color[1] * sky_weight + env.block_color[1] * block_weight,
                    env.sky_color[2] * sky_weight + env.block_color[2] * block_weight,
                ]
            } else {
                [0.0, 0.0, 0.0]
            };

            let final_color = [
                color[0] * chosen + env.ambient[0],
                color[1] * chosen + env.ambient[1],
                color[2] * chosen + env.ambient[2],
            ];
            let index = ((sky as usize * LIGHTMAP_SIZE as usize) + block as usize) * 4;
            for channel in 0..3 {
                pixels[index + channel] = (final_color[channel].clamp(0.0, 1.0) * 255.0) as u8;
            }
            pixels[index + 3] = 255;
        }
    }

    TextureAndView::from_rgb_bytes(
        gpu,
        &pixels,
        wgpu::Extent3d {
            width: LIGHTMAP_SIZE,
            height: LIGHTMAP_SIZE,
            depth_or_array_layers: 1,
        },
        Some("lightmap"),
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .expect("failed to create lightmap texture")
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
