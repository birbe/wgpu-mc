//! Rust implementations of minecraft concepts that are important to us.

use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwap;
use chunk::SectionStorage;
use glam::{IVec2, ivec2};
use indexmap::map::IndexMap;
use minecraft_assets::schemas;
use minecraft_assets::schemas::blockstates::multipart::StateValue;

use crate::mc::entity::BundledEntityInstances;
use crate::mc::resource::ResourceProvider;
use crate::render::pipeline::BLOCK_TEXTURES;
use crate::render::texture_array::{TextureArray, TextureManager};
use crate::util::BindableBuffer;
use crate::{Gpu, WmRenderer};

use self::block::ModelMesh;
use self::resource::ResourcePath;

pub mod block;
pub mod chunk;
pub mod direction;
pub mod entity;
pub mod resource;
/// Take in a block name (not a [ResourcePath]!) and optionally a variant state key, e.g. "facing=north" and format it some way
/// for example, `minecraft:anvil[facing=north]` or `Block{minecraft:anvil}[facing=north]`
pub type BlockVariantFormatter = dyn Fn(&str, Option<&str>) -> String;

pub struct BlockManager {
    /// This maps block state keys to either a [VariantMesh] or a [Multipart] struct. How the keys are formatted
    /// is defined by the user of wgpu-mc. For example `Block{minecraft:anvil}[facing=west]` or `minecraft:anvil#facing=west`
    pub blocks: IndexMap<String, Block>,
}

impl BlockManager {
    pub fn get_model_by_key<'a>(
        &mut self,
        block_name: &str,
        key: impl IntoIterator<Item = (&'a str, &'a StateValue)> + Clone,
        resource_provider: &dyn ResourceProvider,
        block_textures: &TextureArray,
    ) -> Option<(Arc<ModelMesh>, u16)> {
        let block = self.blocks.get_mut(block_name)?;
        block.get_model_by_key(key, resource_provider, block_textures, 0)
    }
}

#[derive(Debug)]
pub enum Block {
    Multipart(Multipart),
    Variants(IndexMap<Vec<(String, StateValue)>, Vec<Arc<ModelMesh>>>),
}

impl Block {
    pub fn get_model(&self, key: u16, _seed: u8) -> Option<Arc<ModelMesh>> {
        Some(match &self {
            Block::Multipart(multipart) => multipart.keys.get_index(key as usize)?.1.clone(),
            //TODO, random variant selection through weight and seed
            Block::Variants(variants) => variants.get_index(key as usize)?.1.first()?.clone(),
        })
    }

    pub fn get_model_by_key<'a>(
        &mut self,
        key: impl IntoIterator<Item = (&'a str, &'a StateValue)> + Clone,
        resource_provider: &dyn ResourceProvider,
        block_textures: &TextureArray,
        //TODO use this
        _seed: u8,
    ) -> Option<(Arc<ModelMesh>, u16)> {
        let key_map: HashMap<&str, &StateValue> = key.clone().into_iter().collect();

        let key_string = key
            .clone()
            .into_iter()
            .map(|(key, value)| {
                format!(
                    "{}={}",
                    key,
                    match value {
                        StateValue::Bool(bool) =>
                            if *bool {
                                "true"
                            } else {
                                "false"
                            },
                        StateValue::String(string) => string,
                    }
                )
            })
            .collect::<Vec<String>>()
            .join(",");

        match self {
            Block::Multipart(multipart) => {
                if let Some(full) = multipart.keys.get_full(&key_string) {
                    return Some((full.2.clone(), full.0 as u16));
                }

                let mesh = multipart.generate_mesh(key, resource_provider, block_textures);
                let index = multipart.keys.len() as u16;
                multipart.keys.insert(key_string, mesh.clone());

                Some((mesh, index))
            }
            Block::Variants(variants) => {
                let full =
                    variants
                        .iter()
                        .enumerate()
                        .find(|(_, (variant_key, _model_mesh))| {
                            variant_key.iter().all(
                                |(variant_property_key, variant_property_value)| {
                                    key_map
                                        .get(&variant_property_key[..])
                                        .map_or(false, |v| v == &variant_property_value)
                                },
                            )
                        })?;

                Some((full.1.1.first()?.clone(), full.0 as u16))
            }
        }
    }
}

#[derive(Debug)]
pub struct Multipart {
    pub cases: Vec<schemas::blockstates::multipart::Case>,
    pub keys: IndexMap<String, Arc<ModelMesh>>,
}

impl Multipart {
    pub fn generate_mesh<'a>(
        &self,
        key: impl IntoIterator<Item = (&'a str, &'a schemas::blockstates::multipart::StateValue)>
        + Clone,
        resource_provider: &dyn ResourceProvider,
        block_textures: &TextureArray,
    ) -> Arc<ModelMesh> {
        let apply_variants = self.cases.iter().filter_map(|case| {
            if case.applies(key.clone()) {
                Some(case.apply.models())
            } else {
                None
            }
        });

        let mesh = ModelMesh::bake(
            apply_variants.into_iter().flatten(),
            resource_provider,
            block_textures,
        )
        .unwrap();

        Arc::new(mesh)
    }
}

pub enum MultipartOrMesh {
    Multipart(Arc<Multipart>),
    Mesh(Arc<ModelMesh>),
}

/// Multipart models are generated dynamically as they can be too complex
pub struct BlockInstance {
    pub render_settings: block::RenderSettings,
    pub block: MultipartOrMesh,
}

#[derive(Default, Clone)]
pub struct SkyState {
    pub color: [f32; 3],
    pub angle: f32,
    pub brightness: f32,
    pub star_shimmer: f32,
    pub moon_phase: i32,
}

#[derive(Default, Clone)]
pub struct RenderEffectsData {
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_shape: f32,
    pub fog_color: [f32; 4],
    pub color_modulator: [f32; 4],
    pub dimension_fog_color: [f32; 4],
}

pub struct Scene {
    pub section_storage: SectionStorage,
    pub camera_section_pos: IVec2,
    pub chunk_buffer: Arc<BindableBuffer>,

    pub indirect_buffer: Arc<wgpu::Buffer>,

    pub entity_instances: HashMap<String, BundledEntityInstances>,
    pub sky_state: ArcSwap<SkyState>,

    pub render_effects: ArcSwap<RenderEffectsData>,

    pub depth_texture: wgpu::Texture,
}

impl Scene {
    pub fn new(wm: &WmRenderer, framebuffer_size: wgpu::Extent3d) -> Self {
        let indirect_buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * 5 * 10000,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let buffer_size = 100000000u64;
        Self {
            section_storage: SectionStorage::new((buffer_size / 4) as u32),
            camera_section_pos: ivec2(0, 0),
            chunk_buffer: Arc::new(BindableBuffer::new_deferred(
                wm,
                buffer_size,
                wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDEX,
                "ssbo",
            )),
            indirect_buffer: Arc::new(indirect_buffer),

            entity_instances: HashMap::new(),
            sky_state: Default::default(),
            render_effects: Default::default(),
            depth_texture: wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: framebuffer_size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            }),
        }
    }

    pub fn resize_depth_texture(&mut self, wm: &WmRenderer, width: u32, height: u32) {
        self.depth_texture.destroy();
        self.depth_texture = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    }
}

/// Minecraft-specific state and data structures go in here
pub struct MinecraftState {
    pub block_manager: ArcSwap<Option<Arc<BlockManager>>>,

    pub resource_provider: Arc<dyn ResourceProvider>,
    pub texture_manager: TextureManager,
}

impl MinecraftState {
    #[must_use]
    pub fn new(wgpu_state: &Gpu, resource_provider: Arc<dyn ResourceProvider>) -> Self {
        MinecraftState {
            texture_manager: TextureManager::new(wgpu_state),
            block_manager: ArcSwap::from_pointee(None),
            resource_provider,
        }
    }

    /// Bake blocks from their blockstates
    ///
    /// # Example
    ///
    ///```ignore
    /// # use wgpu_mc::mc::MinecraftState;
    /// # use wgpu_mc::mc::resource::ResourcePath;
    /// # use wgpu_mc::WmRenderer;
    ///
    /// # let minecraft_state: MinecraftState;
    /// # let wm: WmRenderer;
    ///
    /// minecraft_state.bake_blocks(
    ///     &wm,
    ///     [("minecraft:anvil", &ResourcePath("minecraft:blockstates/anvil.json".into()))]
    /// );
    /// ```
    pub fn build_blocks<'a>(
        &self,
        wm: &WmRenderer,
        block_states: impl IntoIterator<Item = (impl AsRef<str>, &'a ResourcePath)>,
    ) -> BlockManager {
        let textures = self
            .texture_manager
            .textures
            .get()
            .expect("textures not initialised");
        let block_textures = textures.get(BLOCK_TEXTURES).unwrap();
        let mut blocks = IndexMap::new();

        block_states
            .into_iter()
            .for_each(|(block_name, block_state)| {
                let Some(blockstate_json) = self.resource_provider.get_string(block_state) else {
                    log::warn!("missing blockstate asset {}", block_state.0);
                    return;
                };
                let blockstates: schemas::BlockStates = match serde_json::from_str(&blockstate_json)
                {
                    Ok(blockstates) => blockstates,
                    Err(error) => {
                        log::warn!("invalid blockstate asset {}: {error}", block_state.0);
                        return;
                    }
                };

                let block = match &blockstates {
                    schemas::BlockStates::Variants { variants } => {
                        // `variants` is a HashMap, so iteration order is not stable.
                        // Sort it: callers address variants by index (`augment`),
                        // and non-deterministic order makes block models drift.
                        let mut sorted_variants = variants.iter().collect::<Vec<_>>();
                        sorted_variants.sort_by(|(a, _), (b, _)| a.cmp(b));

                        let meshes: IndexMap<Vec<(String, StateValue)>, Vec<Arc<ModelMesh>>> =
                            sorted_variants
                                .into_iter()
                                .map(|(variant_id, variant)| {
                                    let key_iter = if !variant_id.is_empty() {
                                        variant_id
                                            .split(',')
                                            .filter_map(|kv_pair| {
                                                let mut split = kv_pair.split('=');
                                                if kv_pair.is_empty() {
                                                    return None;
                                                }
                                                Some((
                                                    split.next().unwrap().to_string(),
                                                    match split.next().unwrap() {
                                                        "true" => StateValue::Bool(true),
                                                        "false" => StateValue::Bool(false),
                                                        other => StateValue::String(other.into()),
                                                    },
                                                ))
                                            })
                                            .collect::<Vec<_>>()
                                    } else {
                                        vec![]
                                    };
                                    (
                                        key_iter,
                                        variant
                                            .models()
                                            .iter()
                                            .filter_map(|variation| {
                                                ModelMesh::bake(
                                                    std::slice::from_ref(variation),
                                                    &*self.resource_provider,
                                                    block_textures,
                                                )
                                                .ok()
                                                .map(Arc::new)
                                            })
                                            .collect::<Vec<Arc<ModelMesh>>>(),
                                    )
                                })
                                .collect();
                        Block::Variants(meshes)
                    }
                    schemas::BlockStates::Multipart { cases } => Block::Multipart(Multipart {
                        cases: cases.clone(),
                        keys: IndexMap::new(),
                    }),
                };
                blocks.insert(String::from(block_name.as_ref()), block);
            });

        block_textures.upload(wm);
        BlockManager { blocks }
    }

    pub fn bake_blocks<'a>(
        &self,
        wm: &WmRenderer,
        block_states: impl IntoIterator<Item = (impl AsRef<str>, &'a ResourcePath)>,
    ) {
        let manager = self.build_blocks(wm, block_states);
        self.block_manager.store(Arc::new(Some(Arc::new(manager))));
    }
}
