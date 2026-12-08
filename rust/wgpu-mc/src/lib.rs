/*!
# wgpu-mc
wgpu-mc is a pure-Rust crate which is designed to be usable by anyone who needs to render
Minecraft-style scenes using Rust. The main user of this crate at this time is the Minecraft mod
Electrum which replaces Minecraft's official renderer with wgpu-mc.
However, anyone is able to use this crate, and the API is designed to be completely independent
of any single project, allowing anyone to use it. It is mostly batteries-included, except for a
few things.

# Considerations

This crate is unstable and subject to change. The basic structure for features such
as terrain rendering and entity rendering are already in-place but could very well change significantly
in the future.

# Setup

wgpu-mc, as you could have probably guessed, uses the [wgpu](https://github.com/gfx-rs/wgpu) crate
for communicating with the GPU. Assuming you aren't running wgpu-mc headless (if you are, I assume
you already know what you're doing), wgpu-mc can handle surface and device setup for you, as long
as you pass in a valid window handle. See [init_wgpu]

# Rendering

wgpu-mc makes use of a trait called `WmPipeline` to describe any struct which is used for
rendering. There are multiple built in pipelines, but they aren't required to use while rendering.

## Terrain Rendering

The first step to begin terrain rendering is to implement [BlockStateProvider](cr).
This is a trait that provides a block state key for a given coordinate.

## Entity Rendering

To render entities, you need an entity model. wgpu-mc makes no assumptions about how entity models are defined,
so it's up to you to provide them to wgpu-mc.

See the [render::entity] module for an example of rendering an example entity.
 */

use crossbeam_channel::{Receiver, Sender, unbounded};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::mesher::{ChunkMeshInput, Mesher};
use mc::Scene;
pub use minecraft_assets;
use parking_lot::Mutex;
pub use wgpu;
use wgpu::{BindGroupLayout, Surface};

use crate::mc::MinecraftState;
use crate::mc::resource::ResourceProvider;
use crate::render::pipeline::{BLOCK_TEXTURES, ENTITY_TEXTURES, create_bind_group_layouts};
use crate::render::texture_array::{TextureArray, MAX_PAGES};

pub mod mc;
pub mod mesher;
pub mod render {
    pub mod entity;
    pub mod hiz;
    pub mod pipeline;
    pub mod resources;
    pub mod terrain;
    pub mod texture_array;
    pub mod translucency;
}
pub mod texture;
pub mod util;
pub mod graph;

pub use treeculler::Frustum;

/// Provides access to wgpu
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub surface: Mutex<Option<Arc<Surface<'static>>>>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// Owned chunk input queued for meshing
pub type ChunkUpdateData = ChunkMeshInput;

/// The main wgpu-mc renderer struct
/// Resources pertaining to Minecraft go in `MinecraftState`.
///
/// `RenderGraph` is used in tandem with `World` to render scenes.
pub struct WmRenderer {
    pub gpu: Arc<Gpu>,
    pub bind_group_layouts: Arc<HashMap<String, BindGroupLayout>>,
    pub mc: MinecraftState,
    pub mesher: Mesher,
    pub chunk_update_queue: (Sender<ChunkUpdateData>, Receiver<ChunkUpdateData>),
    pub translucency: parking_lot::Mutex<Option<crate::render::translucency::TranslucentPipeline>>,
}

impl WmRenderer {
    pub fn new(display: Arc<Gpu>, resource_provider: Arc<dyn ResourceProvider>) -> WmRenderer {
        let mesher = Mesher::new(&display);
        Self::with_mesher(display, resource_provider, mesher)
    }

    pub fn with_mesher(
        display: Arc<Gpu>,
        resource_provider: Arc<dyn ResourceProvider>,
        mesher: Mesher,
    ) -> Self {
        let mc = MinecraftState::new(&display, resource_provider);
        let (sender, receiver) = unbounded();
        Self {
            bind_group_layouts: Arc::new(create_bind_group_layouts(&display.device)),
            mesher,
            gpu: display,
            mc,
            chunk_update_queue: (sender, receiver),
            translucency: parking_lot::Mutex::new(None),
        }
    }

    pub fn init(&self) {
        let textures = [BLOCK_TEXTURES, ENTITY_TEXTURES]
            .iter()
            .map(|&name| {
                let pages = if name == BLOCK_TEXTURES { MAX_PAGES } else { 1 };
                (name.into(), TextureArray::new(&self.gpu, name, pages))
            })
            .collect();

        let _ = self.mc.texture_manager.textures.set(textures);
    }

    /// Rebuild the GPU translucent draw: compact every visible translucent
    /// section into one vertex/index pair and draw it with a single call.
    /// Until sorting is re-enabled this uses the compaction order directly.
    pub fn prepare_translucent(&self, scene: &mut Scene) {
        // Geometry first: the radix sort is intentionally bypassed for now.
        const SORT_TRANSLUCENT: bool = false;
        let camera_section = scene.camera_section_pos;
        let revision = scene.section_storage.revision();
        // The terrain shader works in a frame anchored at the camera section's
        // origin, so the sort camera is the eye position in that same frame.
        let camera = graph::camera_world_position().unwrap_or([
            camera_section.x as f32 * 16.0,
            64.0,
            camera_section.y as f32 * 16.0,
        ]);
        if let Some(frame) = &scene.translucent_frame {
            let animation_time = [scene.animation_time, 0.0, 0.0, 0.0];
            self.gpu.queue.write_buffer(
                &frame.animation_time,
                0,
                bytemuck::cast_slice(&animation_time),
            );
        }
        let eye = scene.translucent_frame_eye;
        let eye_moved =
            SORT_TRANSLUCENT && (0..3).any(|axis| (camera[axis] - eye[axis]).abs() > 0.5);
        if scene.translucent_frame.is_some()
            && scene.translucent_frame_camera == camera_section
            && scene.translucent_frame_revision == revision
            && !eye_moved
        {
            return;
        }
        let radius = scene.section_storage.width() + 2;
        // TODO: restore the occlusion-visibility filter once the new Hi-Z
        // culler publishes its visible-section list.
        let occlusion_visible: Option<std::collections::HashSet<glam::IVec3>> = None;

        let mut records = Vec::new();
        let mut total_vertex_words = 0u32;
        let mut total_indices = 0u32;
        for (pos, section) in scene.section_storage.iter() {
            let Some(layer) = section.layers.get(2).and_then(Option::as_ref) else {
                continue;
            };
            if occlusion_visible
                .as_ref()
                .is_some_and(|visible| !visible.contains(pos))
            {
                continue;
            }
            let rel_x = pos.x - camera_section.x;
            let rel_z = pos.z - camera_section.y;
            if rel_x.abs() > radius || rel_z.abs() > radius {
                continue;
            }
            let vertex_words = layer.vertex_range.end - layer.vertex_range.start;
            let index_count = layer.index_range.end - layer.index_range.start;
            if index_count == 0 {
                continue;
            }
            records.push(crate::mesher::TranslucentCopy {
                src_vertex_word_start: layer.vertex_range.start,
                src_vertex_words: vertex_words,
                src_index_start: layer.index_range.start,
                src_index_count: index_count,
                dst_vertex_word_start: total_vertex_words,
                dst_index_start: total_indices,
                section_x: rel_x,
                section_y: pos.y,
                section_z: rel_z,
                _pad: 0,
            });
            total_vertex_words += vertex_words;
            total_indices += index_count;
        }

        scene.translucent_frame_camera = camera_section;
        scene.translucent_frame_eye = camera;
        scene.translucent_frame_revision = revision;
        if records.is_empty() {
            scene.translucent_frame = None;
            return;
        }

        let mut pipeline = self.translucency.lock();
        let pipeline = pipeline.get_or_insert_with(|| {
            crate::render::translucency::TranslucentPipeline::new(&self.gpu)
        });
        let section_layout = self.bind_group_layouts.get("ssbo_translucent").unwrap();
        let animations = self
            .mc
            .texture_manager
            .textures
            .get()
            .and_then(|textures| textures.get(crate::render::pipeline::BLOCK_TEXTURES))
            .and_then(|textures| textures.animation_buffers())
            .unwrap_or_else(|| {
                crate::render::texture_array::AnimationBuffers::empty(&self.gpu.device)
            });
        scene.translucent_frame = pipeline.build(
            &self.gpu,
            &scene.chunk_buffer.buffer,
            section_layout,
            &records,
            total_vertex_words,
            total_indices,
            camera,
            SORT_TRANSLUCENT,
            &animations,
            scene.animation_time,
        );
        if let Some(frame) = &scene.translucent_frame {
            log::info!(
                "translucent compact: {} sections, {} faces at camera {:.1?} (sorted: {SORT_TRANSLUCENT})",
                records.len(),
                frame.face_count,
                camera
            );
        }
    }

    /// Explicit blocking drain for offline rendering/tests. Interactive callers
    /// should call `submit_chunk_updates` each frame instead.
    pub fn finish_chunk_updates(&self, scene: &mut Scene) {
        while !self.chunk_update_queue.1.is_empty() || !self.mesher.is_idle() {
            // Offline drain: bypass the interactive per-frame cap so this
            // completes instead of taking one frame per 32 sections.
            self.mesher.begin_frame();
            self.mesher.submit_chunk_updates(self, scene);
            self.gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("mesh GPU poll failed");
        }
    }

    pub fn get_backend_description(&self) -> String {
        format!(
            "wgpu {} ({})",
            env!("WGPUMC_WGPU_VER"),
            self.gpu.adapter.get_info().backend.to_str()
        )
    }
}
