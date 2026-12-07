//! Fixed-size texture arrays used by terrain and entity rendering.
//!
//! Each sprite gets one layer. This replaces the old atlas allocator: no packing,
//! no UV remapping, and no atlas-sized row-pitch bugs.

use std::collections::HashMap;
use std::sync::Arc;

use image::RgbaImage;
use parking_lot::Mutex;
use serde_derive::Deserialize;
use std::sync::OnceLock;
use wgpu::util::DeviceExt;
use wgpu::Extent3d;

use crate::mc::chunk::RenderLayer;
use crate::mc::resource::ResourcePath;
use crate::texture::TextureAndView;
use crate::{Gpu, WmRenderer};

/// All sprite layers currently share this size. 64x64 covers vanilla and most
/// common packs; larger packs can be paged later.
pub const LAYER_SIZE: u32 = 64;
/// Device texture-array layer limit is 2048 on the Metal backend. Animated
/// textures consume one layer per frame, so the allocator reports when full.
pub const MAX_LAYERS: u32 = 2048;

#[derive(Copy, Clone, Debug)]
pub struct Sprite {
    pub layer: u16,
    pub width: u16,
    pub height: u16,
    pub render_layer: RenderLayer,
}

/// Per-base-layer animation record. `timeline_offset` indexes the tick table;
/// `cycle_ticks` is the animation length. A zero cycle means "static sprite".
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AnimationEntry {
    pub timeline_offset: u32,
    pub cycle_ticks: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub _pad: u32,
}

/// One tick of one animation. The shader blends layer1 -> layer2 using
/// `(game_time - frame_start) / frame_duration` when interpolation is enabled.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AnimationTick {
    pub layer1: u32,
    pub layer2: u32,
    pub frame_start: u32,
    pub frame_duration: u32,
}

pub struct AnimationBuffers {
    pub entries: Arc<wgpu::Buffer>,
    pub ticks: Arc<wgpu::Buffer>,
    pub entry_count: u32,
    pub tick_count: u32,
}

impl AnimationBuffers {
    /// Bindable fallback for scenes created before any texture is uploaded.
    pub fn empty(device: &wgpu::Device) -> Arc<Self> {
        let entry = AnimationEntry::default();
        let tick = AnimationTick::default();
        let entries = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("empty animation entries"),
            contents: bytemuck::bytes_of(&entry),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ticks = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("empty animation ticks"),
            contents: bytemuck::bytes_of(&tick),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Arc::new(Self {
            entries: Arc::new(entries),
            ticks: Arc::new(ticks),
            entry_count: 1,
            tick_count: 1,
        })
    }
}

#[derive(Deserialize)]
struct McMeta {
    animation: Option<AnimationMetadata>,
}

#[derive(Deserialize)]
struct AnimationMetadata {
    #[serde(default = "default_frame_time")]
    frametime: u32,
    #[serde(default)]
    interpolate: bool,
    width: Option<u32>,
    height: Option<u32>,
    frames: Option<Vec<FrameDef>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FrameDef {
    Index(u32),
    Timed { index: u32, time: Option<u32> },
}

fn default_frame_time() -> u32 {
    1
}

struct Builder {
    sprites: HashMap<String, Sprite>,
    pending: Vec<(u16, RgbaImage)>,
    next_layer: u16,
    animation_entries: Vec<AnimationEntry>,
    animation_ticks: Vec<AnimationTick>,
}

pub struct TextureArray {
    builder: Mutex<Builder>,
    animations: Mutex<Option<Arc<AnimationBuffers>>>,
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
                animation_entries: Vec::new(),
                animation_ticks: Vec::new(),
            }),
            animations: Mutex::new(None),
            texture: Arc::new(texture),
        }
    }

    pub fn get_sprite(&self, path: &str) -> Option<Sprite> {
        self.builder.lock().sprites.get(path).copied()
    }

    pub fn animation_buffers(&self) -> Option<Arc<AnimationBuffers>> {
        self.animations.lock().clone()
    }

    /// Decode and queue a set of sprites. Decoding happens outside the builder lock.
    pub fn allocate<'a, T>(
        &self,
        images: impl IntoIterator<Item = (&'a ResourcePath, &'a T, Option<&'a [u8]>)>,
    ) where
        T: AsRef<[u8]> + 'a,
    {
        for (path, bytes, mcmeta) in images {
            let Ok(image) = image::load_from_memory(bytes.as_ref()) else {
                log::warn!("failed to decode texture {}", path.0);
                continue;
            };
            let rgba = image.to_rgba8();
            let (image_width, image_height) = rgba.dimensions();
            let metadata = mcmeta
                .and_then(|bytes| serde_json::from_slice::<McMeta>(bytes).ok())
                .and_then(|meta| meta.animation);

            // Vanilla animated textures are vertical strips. If `.mcmeta`
            // does not specify a frame size, use the texture width as both
            // frame dimensions.
            let implied_strip = image_width <= LAYER_SIZE
                && image_height > image_width
                && image_height % image_width == 0;
            let frame_width = metadata
                .as_ref()
                .and_then(|meta| meta.width)
                .unwrap_or(image_width);
            let frame_height = metadata
                .as_ref()
                .and_then(|meta| meta.height)
                .unwrap_or(if implied_strip { image_width } else { image_height });
            if frame_width == 0
                || frame_height == 0
                || frame_width > LAYER_SIZE
                || frame_height > LAYER_SIZE
                || frame_width > image_width
                || image_height % frame_height != 0
            {
                log::warn!(
                    "texture {} is {}x{} with unsupported frame size {}x{}",
                    path.0,
                    image_width,
                    image_height,
                    frame_width,
                    frame_height
                );
                continue;
            }
            let frame_count = (image_height / frame_height).max(1);

            let mut frames = Vec::with_capacity(frame_count as usize);
            let mut has_transparent = false;
            let mut has_translucent = false;
            for frame_index in 0..frame_count {
                let frame = if frame_count == 1 {
                    rgba.clone()
                } else {
                    image::imageops::crop_imm(
                        &rgba,
                        0,
                        frame_index * frame_height,
                        frame_width,
                        frame_height,
                    )
                    .to_image()
                };
                for pixel in frame.pixels() {
                    let alpha = pixel.0[3];
                    has_transparent |= alpha == 0;
                    has_translucent |= alpha != 0 && alpha != u8::MAX;
                }
                frames.push(frame);
            }
            let render_layer = if has_translucent {
                RenderLayer::Transparent
            } else if has_transparent {
                RenderLayer::Cutout
            } else {
                RenderLayer::Solid
            };

            let mut builder = self.builder.lock();
            if builder.sprites.contains_key(&path.0) {
                continue;
            }
            if builder.next_layer as u32 + frame_count > MAX_LAYERS {
                log::warn!("texture array is full; skipping {}", path.0);
                continue;
            }
            let first_layer = builder.next_layer;
            for (frame_index, frame) in frames.into_iter().enumerate() {
                builder
                    .pending
                    .push((first_layer + frame_index as u16, frame));
            }
            builder.next_layer += frame_count as u16;
            *self.animations.lock() = None;

            let first_layer_index = first_layer as usize;
            if frame_count > 1 {
                let frametime = metadata
                    .as_ref()
                    .map(|meta| meta.frametime.max(1))
                    .unwrap_or(1);
                let interpolate = metadata
                    .as_ref()
                    .is_some_and(|meta| meta.interpolate);
                let frame_defs: Vec<(u32, u32)> = match metadata
                    .as_ref()
                    .and_then(|meta| meta.frames.as_ref())
                {
                    Some(frame_defs) if !frame_defs.is_empty() => frame_defs
                        .iter()
                        .map(|frame| match frame {
                            FrameDef::Index(index) => (*index, frametime),
                            FrameDef::Timed { index, time } => {
                                (*index, time.unwrap_or(frametime).max(1))
                            }
                        })
                        .map(|(index, time)| (index.min(frame_count - 1), time))
                        .collect(),
                    _ => (0..frame_count).map(|index| (index, frametime)).collect(),
                };

                let timeline_offset = builder.animation_ticks.len() as u32;
                let mut frame_start = 0u32;
                let mut cycle_ticks = 0u32;
                for (index, (frame_index, duration)) in frame_defs.iter().enumerate() {
                    let next_index = frame_defs[(index + 1) % frame_defs.len()].0;
                    let layer1 = first_layer as u32 + *frame_index;
                    let layer2 = if interpolate {
                        first_layer as u32 + next_index
                    } else {
                        layer1
                    };
                    for _ in 0..*duration {
                        builder.animation_ticks.push(AnimationTick {
                            layer1,
                            layer2,
                            frame_start,
                            frame_duration: *duration,
                        });
                    }
                    frame_start += *duration;
                    cycle_ticks += *duration;
                }
                builder
                    .animation_entries
                    .resize(first_layer_index + frame_count as usize, AnimationEntry::default());
                for frame in 0..frame_count as usize {
                    let entry = &mut builder.animation_entries[first_layer_index + frame];
                    entry.width = frame_width;
                    entry.height = frame_height;
                }
                builder.animation_entries[first_layer_index] = AnimationEntry {
                    timeline_offset,
                    cycle_ticks,
                    flags: u32::from(interpolate),
                    width: frame_width,
                    height: frame_height,
                    _pad: 0,
                };
            } else {
                builder
                    .animation_entries
                    .resize(first_layer_index + 1, AnimationEntry::default());
                let entry = &mut builder.animation_entries[first_layer_index];
                entry.width = frame_width;
                entry.height = frame_height;
            }

            builder.sprites.insert(
                path.0.clone(),
                Sprite {
                    layer: first_layer,
                    width: frame_width as u16,
                    height: frame_height as u16,
                    render_layer,
                },
            );
        }
    }

    /// Upload queued sprites to their array layers.
    pub fn upload(&self, wm: &WmRenderer) {
        let mut builder = self.builder.lock();
        for (layer, mut image) in builder.pending.drain(..) {
            // Alpha-0 texels contribute no colour, but the hardware still
            // linearly filters their RGB. Give them the sprite's average
            // opaque colour so cutout/leaves do not darken at distance.
            let mut bleed = [0u32; 3];
            let mut bleed_count = 0u32;
            for pixel in image.pixels() {
                let alpha = pixel[3] as u32;
                if alpha != 0 {
                    bleed[0] += pixel[0] as u32;
                    bleed[1] += pixel[1] as u32;
                    bleed[2] += pixel[2] as u32;
                    bleed_count += 1;
                }
            }
            let bleed = if bleed_count == 0 {
                [0, 0, 0]
            } else {
                [
                    (bleed[0] / bleed_count) as u8,
                    (bleed[1] / bleed_count) as u8,
                    (bleed[2] / bleed_count) as u8,
                ]
            };
            for pixel in image.pixels_mut() {
                if pixel[3] == 0 {
                    pixel[0] = bleed[0];
                    pixel[1] = bleed[1];
                    pixel[2] = bleed[2];
                }
            }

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
                    mip_data = mip_downsample(&mip_data, mip_size, next_size, bleed);
                    mip_size = next_size;
                }
            }
        }

        if self.animations.lock().is_none() {
            let entry_count = (builder.next_layer as usize)
                .max(builder.animation_entries.len())
                .max(1);
            let mut entries = builder.animation_entries.clone();
            entries.resize(entry_count, AnimationEntry::default());
            let mut ticks = builder.animation_ticks.clone();
            if ticks.is_empty() {
                ticks.push(AnimationTick::default());
            }
            let tick_count = ticks.len() as u32;
            log::info!(
                "texture animation table: {} layers, {} entries, {} ticks",
                builder.next_layer,
                entry_count,
                tick_count
            );
            let entries = wm
                .gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("animation entries"),
                    contents: bytemuck::cast_slice(&entries),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let ticks = wm
                .gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("animation ticks"),
                    contents: bytemuck::cast_slice(&ticks),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            *self.animations.lock() = Some(Arc::new(AnimationBuffers {
                entries: Arc::new(entries),
                ticks: Arc::new(ticks),
                entry_count: entry_count as u32,
                tick_count,
            }));
        }
    }
}

/// Alpha-weighted 2x2 box reduction. Averaging RGBA components independently
/// makes cutout/translucent textures darker at every mip because transparent
/// black pixels contribute RGB=0.
fn mip_downsample(source: &[u8], src_size: u32, dst_size: u32, bleed: [u8; 3]) -> Vec<u8> {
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
            } else {
                output[out..out + 3].copy_from_slice(&bleed);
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
