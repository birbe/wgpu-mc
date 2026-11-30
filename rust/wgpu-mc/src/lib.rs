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
use std::collections::HashMap;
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
use crate::render::texture_array::TextureArray;

pub mod mc;
pub mod mesher;
pub mod render;
pub mod texture;
pub mod util;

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
        }
    }

    pub fn init(&self) {
        let textures = [BLOCK_TEXTURES, ENTITY_TEXTURES]
            .iter()
            .map(|&name| (name.into(), TextureArray::new(&self.gpu, name)))
            .collect();

        let _ = self.mc.texture_manager.textures.set(textures);
    }

    pub fn submit_chunk_updates(&self, scene: &mut Scene) {
        self.mesher.submit_chunk_updates(self, scene);
    }

    /// Explicit blocking drain for offline rendering/tests. Interactive callers
    /// should call `submit_chunk_updates` each frame instead.
    pub fn finish_chunk_updates(&self, scene: &mut Scene) {
        while !self.chunk_update_queue.1.is_empty() || !self.mesher.is_idle() {
            self.submit_chunk_updates(scene);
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
