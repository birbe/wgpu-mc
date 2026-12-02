//! Fixed-size texture arrays used by terrain and entity rendering.
//!
//! Each sprite gets one layer. This replaces the old atlas allocator: no packing,
//! no UV remapping, and no atlas-sized row-pitch bugs.

use std::collections::HashMap;
use std::sync::Arc;

use image::RgbaImage;
use parking_lot::Mutex;
use std::sync::OnceLock;
use wgpu::Extent3d;

use crate::mc::chunk::RenderLayer;
use crate::mc::resource::ResourcePath;
use crate::texture::TextureAndView;
use crate::{Gpu, WmRenderer};

/// All sprite layers currently share this size. 64x64 covers vanilla and most
/// common packs; larger packs can be paged later.
pub const LAYER_SIZE: u32 = 64;
pub const MAX_LAYERS: u32 = 2048;

#[derive(Copy, Clone, Debug)]
pub struct Sprite {
    pub layer: u16,
    pub width: u16,
    pub height: u16,
    pub render_layer: RenderLayer,
}

struct Builder {
    sprites: HashMap<String, Sprite>,
    pending: Vec<(u16, RgbaImage)>,
    next_layer: u16,
}

pub struct TextureArray {
    builder: Mutex<Builder>,
    pub texture: Arc<TextureAndView>,
}

impl TextureArray {
    pub fn new(gpu: &Gpu, label: &str) -> Self {
        let zeroed = vec![0u8; (LAYER_SIZE * LAYER_SIZE * MAX_LAYERS * 4) as usize];
        let texture = TextureAndView::from_rgba_bytes_array(
            gpu,
            &zeroed,
            LAYER_SIZE,
            MAX_LAYERS,
            Some(label),
        )
        .expect("failed to create texture array");

        Self {
            builder: Mutex::new(Builder {
                sprites: HashMap::new(),
                pending: Vec::new(),
                next_layer: 0,
            }),
            texture: Arc::new(texture),
        }
    }

    pub fn get_sprite(&self, path: &str) -> Option<Sprite> {
        self.builder.lock().sprites.get(path).copied()
    }

    /// Decode and queue a set of sprites. Decoding happens outside the builder lock.
    pub fn allocate<'a, T>(&self, images: impl IntoIterator<Item = (&'a ResourcePath, &'a T)>)
    where
        T: AsRef<[u8]> + 'a,
    {
        for (path, bytes) in images {
            let Ok(image) = image::load_from_memory(bytes.as_ref()) else {
                log::warn!("failed to decode texture {}", path.0);
                continue;
            };
            let rgba = image.to_rgba8();
            let (width, height) = rgba.dimensions();
            // Animated textures are vertical frame strips (for example
            // water_still is 16x512). The array stores one layer per sprite,
            // so keep the first frame instead of rejecting the texture.
            let rgba = if width > LAYER_SIZE || height > LAYER_SIZE {
                if width > 0 && width <= LAYER_SIZE && height > width && height % width == 0 {
                    image::imageops::crop_imm(&rgba, 0, 0, width, width).to_image()
                } else {
                    log::warn!(
                        "texture {} is {}x{}, larger than the {}px layer size",
                        path.0,
                        width,
                        height,
                        LAYER_SIZE
                    );
                    continue;
                }
            } else {
                rgba
            };
            let (width, height) = rgba.dimensions();

            let mut builder = self.builder.lock();
            if builder.sprites.contains_key(&path.0) {
                continue;
            }
            if builder.next_layer >= MAX_LAYERS as u16 {
                log::warn!("texture array is full; skipping {}", path.0);
                continue;
            }
            let layer = builder.next_layer;
            builder.next_layer += 1;
            let mut has_transparent = false;
            let mut has_translucent = false;
            for pixel in rgba.pixels() {
                let alpha = pixel.0[3];
                has_transparent |= alpha == 0;
                has_translucent |= alpha != 0 && alpha != u8::MAX;
                if has_transparent && has_translucent {
                    break;
                }
            }
            let render_layer = if has_translucent {
                RenderLayer::Transparent
            } else if has_transparent {
                RenderLayer::Cutout
            } else {
                RenderLayer::Solid
            };
            builder.sprites.insert(
                path.0.clone(),
                Sprite {
                    layer,
                    width: width as u16,
                    height: height as u16,
                    render_layer,
                },
            );
            builder.pending.push((layer, rgba));
        }
    }

    /// Upload queued sprites to their array layers.
    pub fn upload(&self, wm: &WmRenderer) {
        let mut builder = self.builder.lock();
        for (layer, image) in builder.pending.drain(..) {
            // Edge-extend the sprite across the whole 64x64 layer. Leaving the
            // rest transparent-black made bilinear filtering and mip generation
            // average the block texture with black, producing dark fringes.
            let mut padded = vec![0u8; (LAYER_SIZE * LAYER_SIZE * 4) as usize];
            let width = image.width();
            let height = image.height();
            let source = image.as_raw();
            for y in 0..LAYER_SIZE {
                let sy = y.min(height.saturating_sub(1));
                for x in 0..LAYER_SIZE {
                    let sx = x.min(width.saturating_sub(1));
                    let src = ((sy * width + sx) * 4) as usize;
                    let dst = ((y * LAYER_SIZE + x) * 4) as usize;
                    padded[dst..dst + 4].copy_from_slice(&source[src..src + 4]);
                }
            }

            let mip_levels = self.texture.texture.mip_level_count();
            let mut mip_data = padded;
            let mut mip_size = LAYER_SIZE;
            for mip_level in 0..mip_levels {
                wm.gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.texture.texture,
                        mip_level,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &mip_data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(mip_size * 4),
                        rows_per_image: Some(mip_size),
                    },
                    Extent3d {
                        width: mip_size,
                        height: mip_size,
                        depth_or_array_layers: 1,
                    },
                );

                if mip_level + 1 < mip_levels {
                    let next_size = (mip_size / 2).max(1);
                    mip_data = mip_downsample(&mip_data, mip_size, next_size);
                    mip_size = next_size;
                }
            }
        }
    }
}

/// Alpha-weighted 2x2 box reduction. Averaging RGBA components independently
/// makes cutout/translucent textures darker at every mip because transparent
/// black pixels contribute RGB=0.
fn mip_downsample(source: &[u8], src_size: u32, dst_size: u32) -> Vec<u8> {
    let mut output = vec![0u8; (dst_size * dst_size * 4) as usize];
    for y in 0..dst_size {
        for x in 0..dst_size {
            let mut red = 0u32;
            let mut green = 0u32;
            let mut blue = 0u32;
            let mut alpha_sum = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sx = (x * 2 + dx).min(src_size - 1);
                    let sy = (y * 2 + dy).min(src_size - 1);
                    let index = ((sy * src_size + sx) * 4) as usize;
                    let alpha = source[index + 3] as u32;
                    alpha_sum += alpha;
                    red += source[index] as u32 * alpha;
                    green += source[index + 1] as u32 * alpha;
                    blue += source[index + 2] as u32 * alpha;
                }
            }
            let out = ((y * dst_size + x) * 4) as usize;
            if alpha_sum > 0 {
                output[out] = ((red + alpha_sum / 2) / alpha_sum).min(255) as u8;
                output[out + 1] = ((green + alpha_sum / 2) / alpha_sum).min(255) as u8;
                output[out + 2] = ((blue + alpha_sum / 2) / alpha_sum).min(255) as u8;
            }
            output[out + 3] = ((alpha_sum + 2) / 4).min(255) as u8;
        }
    }
    output
}

impl std::fmt::Debug for TextureArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureArray")
            .field("layers", &self.builder.lock().next_layer)
            .finish()
    }
}

pub struct TextureManager {
    pub default_sampler: Arc<wgpu::Sampler>,
    pub textures: OnceLock<HashMap<String, TextureArray>>,
}

impl TextureManager {
    #[must_use]
    pub fn new(wgpu_state: &Gpu) -> Self {
        let sampler = wgpu_state.device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            // Keep the pixel-art look: mip levels still kick in, but never
            // blur individual texels with linear minification.
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // 4 levels is the vanilla default; beyond that the 16px sprite is
            // already a few texels and the layer padding dominates.
            lod_max_clamp: 4.0,
            ..Default::default()
        });

        Self {
            default_sampler: Arc::new(sampler),
            textures: OnceLock::new(),
        }
    }
}
