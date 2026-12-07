//! Rust implementations of minecraft concepts that are important to us.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use chunk::SectionStorage;
use glam::{IVec2, IVec3, ivec2};
use minecraft_assets::schemas;
use minecraft_assets::schemas::blockstates::multipart::StateValue;
use serde_derive::Deserialize;

use crate::render::entity::BundledEntityInstances;
use crate::mc::resource::ResourceProvider;
use crate::render::pipeline::BLOCK_TEXTURES;
use crate::render::texture_array::{Sprite, TextureArray, TextureManager};
use crate::util::BindableBuffer;
use crate::{Gpu, WmRenderer};

use self::block::ModelMesh;
use self::resource::ResourcePath;

pub mod block;
pub mod chunk;
pub mod direction;
pub mod resource;
/// Take in a block name (not a [ResourcePath]!) and optionally a variant state key, e.g. "facing=north" and format it some way
/// for example, `minecraft:anvil[facing=north]` or `Block{minecraft:anvil}[facing=north]`
pub type BlockVariantFormatter = dyn Fn(&str, Option<&str>) -> String;

#[derive(Copy, Clone, Debug)]
pub struct FluidVisual {
    pub still: Sprite,
    pub flowing: Sprite,
    pub overlay: Option<Sprite>,
    pub render_layer: chunk::RenderLayer,
    pub tint: bool,
}

#[derive(Deserialize)]
struct FluidModelsFile {
    fluids: Vec<FluidModelEntry>,
}

#[derive(Deserialize)]
struct FluidModelEntry {
    kind: u8,
    still: String,
    flowing: String,
    overlay: Option<String>,
    #[serde(default)]
    tint: bool,
    render_layer: Option<String>,
}

fn load_fluid_visuals(wm: &WmRenderer, block_textures: &TextureArray) -> [Option<FluidVisual>; 3] {
    let mut visuals = [None, None, None];
    let Some(source) = wm
        .mc
        .resource_provider
        .get_string(&ResourcePath("wgpu_mc:fluid_models.json".into()))
    else {
        log::error!("missing wgpu_mc:fluid_models.json; fluid terrain disabled");
        return visuals;
    };
    let Ok(config) = serde_json::from_str::<FluidModelsFile>(&source) else {
        log::error!("failed to parse wgpu_mc:fluid_models.json");
        return visuals;
    };

    // Fluid textures are referenced by this model file, not by block models,
    // so make sure the atlas contains them before resolving sprites.
    let mut needed = Vec::new();
    let mut seen = HashSet::new();
    for entry in &config.fluids {
        for path in [Some(&entry.still), Some(&entry.flowing), entry.overlay.as_ref()]
            .into_iter()
            .flatten()
        {
            if block_textures.get_sprite(path).is_some() || !seen.insert(path.clone()) {
                continue;
            }
            let texture_path = ResourcePath(path.clone())
                .prepend("textures/")
                .append(".png");
            let Some(bytes) = wm.mc.resource_provider.get_bytes(&texture_path) else {
                log::warn!("fluid sprite {path} is missing from the resource provider");
                continue;
            };
            let mcmeta = wm
                .mc
                .resource_provider
                .get_bytes(&texture_path.append(".mcmeta"));
            needed.push((ResourcePath(path.clone()), bytes, mcmeta));
        }
    }
    if !needed.is_empty() {
        block_textures.allocate(
            needed
                .iter()
                .map(|(path, data, mcmeta)| (path, data, mcmeta.as_deref())),
        );
        block_textures.upload(wm);
    }

    for entry in config.fluids {
        let Some(still) = block_textures.get_sprite(&entry.still) else {
            log::warn!("fluid {} still sprite {} is missing", entry.kind, entry.still);
            continue;
        };
        let Some(flowing) = block_textures.get_sprite(&entry.flowing) else {
            log::warn!(
                "fluid {} flowing sprite {} is missing",
                entry.kind,
                entry.flowing
            );
            continue;
        };
        let overlay = entry
            .overlay
            .as_deref()
            .and_then(|path| block_textures.get_sprite(path));
        let render_layer = match entry.render_layer.as_deref() {
            Some("solid") => chunk::RenderLayer::Solid,
            Some("cutout") => chunk::RenderLayer::Cutout,
            Some("transparent") => chunk::RenderLayer::Transparent,
            Some(other) => {
                log::warn!("fluid {} has unknown render_layer {other}", entry.kind);
                still.render_layer
            }
            None => still.render_layer,
        };
        let kind = entry.kind as usize;
        if kind >= visuals.len() {
            log::warn!("fluid kind {} is out of range", entry.kind);
            continue;
        }
        visuals[kind] = Some(FluidVisual {
            still,
            flowing,
            overlay,
            render_layer,
            tint: entry.tint,
        });
    }
    visuals
}

pub struct BlockManager {
    /// Indexed by `BlockstateKey::block`. Names are only resolved during registration.
    pub blocks: Vec<Block>,
    /// Parallel to `blocks`, retained for resource registration.
    pub names: Vec<String>,
    /// Data-driven fluid visuals (still/flowing/overlay sprites), indexed by
    /// `crate::mc::chunk::FLUID_*`.
    pub fluid_visuals: [Option<FluidVisual>; 3],
    pub(crate) mesh_models: std::sync::OnceLock<Arc<crate::mesher::BlockModels>>,
}

impl BlockManager {
    /// Freeze dense meshing data after resolving the registered state variants.
    pub fn mesh_models(&self) -> Arc<crate::mesher::BlockModels> {
        self.mesh_models
            .get_or_init(|| Arc::new(crate::mesher::BlockModels::build(self)))
            .clone()
    }

    pub fn block_index(&self, name: &str) -> Option<u16> {
        self.names
            .iter()
            .position(|entry| entry == name)
            .and_then(|i| i.try_into().ok())
    }

    pub fn get_model(&self, key: block::BlockstateKey) -> Option<&Arc<ModelMesh>> {
        self.blocks
            .get(key.block as usize)?
            .get_model(key.augment, 0)
    }

    pub fn get_model_by_key<'a>(
        &mut self,
        block_name: &str,
        key: impl IntoIterator<Item = (&'a str, &'a StateValue)> + Clone,
        resource_provider: &dyn ResourceProvider,
        block_textures: &TextureArray,
    ) -> Option<(Arc<ModelMesh>, u16)> {
        let index = self.block_index(block_name)? as usize;
        let _ = self.mesh_models.take();
        let block = self.blocks.get_mut(index)?;
        block.get_model_by_key(key, resource_provider, block_textures, 0)
    }
}

pub type VariantKey = Vec<(String, StateValue)>;
pub type BlockVariants = Vec<(VariantKey, Vec<Arc<ModelMesh>>)>;

#[derive(Debug)]
pub enum Block {
    Multipart(Multipart),
    Variants(BlockVariants),
}

impl Block {
    pub fn get_model(&self, key: u16, _seed: u8) -> Option<&Arc<ModelMesh>> {
        Some(match &self {
            Block::Multipart(multipart) => &multipart.keys.get(key as usize)?.1,
            //TODO, random variant selection through weight and seed
            Block::Variants(variants) => variants.get(key as usize)?.1.first()?,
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
                if let Some((index, (_, mesh))) = multipart
                    .keys
                    .iter()
                    .enumerate()
                    .find(|(_, (k, _))| k == &key_string)
                {
                    return Some((mesh.clone(), index as u16));
                }

                let mesh = multipart.generate_mesh(key, resource_provider, block_textures);
                let index = multipart.keys.len() as u16;
                multipart.keys.push((key_string, mesh.clone()));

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
    pub keys: Vec<(String, Arc<ModelMesh>)>,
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

        let mesh = match ModelMesh::bake(
            apply_variants.into_iter().flatten(),
            resource_provider,
            block_textures,
        ) {
            Ok(mesh) => mesh,
            Err(error) => {
                // A malformed multipart model must not abort section meshing
                // (and panicking across the JNI boundary aborts the JVM).
                log::warn!("failed to bake multipart block model: {error:?}");
                ModelMesh {
                    north: Vec::new(),
                    south: Vec::new(),
                    west: Vec::new(),
                    east: Vec::new(),
                    up: Vec::new(),
                    down: Vec::new(),
                    any: Vec::new(),
                    cull: 0,
                    layer: crate::mc::chunk::RenderLayer::Solid,
                }
            }
        };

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

#[derive(Clone)]
pub struct SkyState {
    pub color: [f32; 3],
    pub angle: f32,
    pub brightness: f32,
    pub star_shimmer: f32,
    pub moon_phase: i32,
}

impl Default for SkyState {
    fn default() -> Self {
        Self {
            color: [0.47, 0.65, 1.0],
            angle: 0.0,
            brightness: 1.0,
            star_shimmer: 0.0,
            moon_phase: 0,
        }
    }
}

#[derive(Clone)]
pub struct RenderEffectsData {
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_shape: f32,
    pub fog_color: [f32; 4],
    pub color_modulator: [f32; 4],
    pub dimension_fog_color: [f32; 4],
}

impl Default for RenderEffectsData {
    fn default() -> Self {
        Self {
            fog_start: 512.0,
            fog_end: 1024.0,
            fog_shape: 0.0,
            fog_color: [0.47, 0.65, 1.0, 1.0],
            color_modulator: [1.0, 1.0, 1.0, 1.0],
            dimension_fog_color: [0.47, 0.65, 1.0, 0.0],
        }
    }
}

pub struct Scene {
    pub section_storage: SectionStorage,
    pub camera_section_pos: IVec2,
    pub chunk_buffer: Arc<BindableBuffer>,

    /// Slot-stable GPU mirror of [`Self::section_storage`] for the task/mesh
    /// shaders (`sections[]` in section_common.slang).
    pub section_table: crate::render::terrain::SectionTable,
    /// Task/mesh shader renderer; `None` until first used.
    pub mesh_shader: Option<crate::render::terrain::MeshShaderRenderer>,

    pub indirect_buffer: Arc<wgpu::Buffer>,

    pub entity_instances: HashMap<String, BundledEntityInstances>,
    pub sky_state: ArcSwap<SkyState>,

    pub render_effects: ArcSwap<RenderEffectsData>,

    /// GPU-compacted and GPU-sorted translucent terrain, rebuilt when the
    /// camera or the set of translucent sections changes. Drawn as one call.
    pub translucent_frame: Option<crate::render::translucency::TranslucentFrame>,
    /// Game time in ticks, including the fractional partial tick. Used by the
    /// mesh shaders to select and interpolate animated texture frames.
    pub animation_time: f32,
    /// Cache key for `translucent_frame`.
    pub translucent_frame_camera: IVec2,
    pub translucent_frame_eye: [f32; 3],
    pub translucent_frame_revision: u64,
    
    /// Sections whose mesh changed since the previous prepass.
    pub dirty_sections: HashSet<IVec3>,
    /// Draws the Hi-Z mip chain as a debug overlay.
    pub hiz_debug: bool,

    pub depth_texture: wgpu::Texture,
}

impl Scene {
    /// Reconcile the section table against [`Self::section_storage`] and
    /// lazily create the mesh shader renderer. Call once per
    /// `submit_chunk_updates`, after geometry has been installed and copied.
    pub fn sync_mesh_shader(&mut self, wm: &WmRenderer) {
        self.section_table.sync(&self.section_storage);
        if self.mesh_shader.is_none() {
            let chunk_buffer = Arc::clone(&self.chunk_buffer);
            let section_table = &mut self.section_table;
            self.mesh_shader = Some(crate::render::terrain::MeshShaderRenderer::new(
                wm,
                section_table,
                chunk_buffer,
            ));
        }
        self.section_table.flush(&wm.gpu.queue);
        if let Some(mesh_shader) = &mut self.mesh_shader {
            mesh_shader.sync_animation_buffers(wm);
            mesh_shader.max_quads = Some(self.section_table.max_quads());
        }
    }

    pub fn new(wm: &WmRenderer, framebuffer_size: wgpu::Extent3d) -> Self {
        let indirect_buffer = wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * 5 * 10000,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        // A 32-chunk view distance already uses ~460 MiB of dense terrain on
        // the test world. Keep a full gigabyte when the adapter allows it so a
        // burst of section updates cannot exhaust the shared mesh buffer.
        let limits = wm.gpu.device.limits();
        let buffer_size = 1_000_000_000u64
            .min(limits.max_buffer_size as u64)
            .min(limits.max_storage_buffer_binding_size as u64);
        log::info!(
            "scene section buffer: {:.1} MiB (device max buffer {:.1} MiB, max binding {:.1} MiB)",
            buffer_size as f64 / (1024.0 * 1024.0),
            limits.max_buffer_size as f64 / (1024.0 * 1024.0),
            limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0),
        );
        Self {
            section_storage: SectionStorage::new((buffer_size / 4) as u32),
            camera_section_pos: ivec2(0, 0),
            chunk_buffer: Arc::new(BindableBuffer::new_deferred(
                wm,
                buffer_size,
                wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDEX,
                "ssbo",
            )),
            section_table: crate::render::terrain::SectionTable::new(&wm.gpu),
            mesh_shader: None,
            indirect_buffer: Arc::new(indirect_buffer),

            entity_instances: HashMap::new(),
            sky_state: Default::default(),
            render_effects: Default::default(),
            translucent_frame: None,
            animation_time: 0.0,
            translucent_frame_camera: ivec2(i32::MIN, i32::MIN),
            translucent_frame_eye: [f32::MAX; 3],
            translucent_frame_revision: u64::MAX,
            dirty_sections: HashSet::new(),
            hiz_debug: std::env::var_os("WGPU_MC_HIZ_DEBUG").is_some(),
            depth_texture: wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: framebuffer_size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // The Hi-Z copy bind group points at the old depth view; point it at
        // the recreated texture even if the new size happens to be identical.
        if let Some(mesh_shader) = &mut self.mesh_shader {
            mesh_shader.refresh_hiz_source(&wm.gpu, &self.depth_texture);
        }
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
        let mut blocks = Vec::new();
        let mut names = Vec::new();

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

                        let meshes: BlockVariants = sorted_variants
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
                        keys: Vec::new(),
                    }),
                };
                names.push(String::from(block_name.as_ref()));
                blocks.push(block);
            });

        block_textures.upload(wm);
        // Fluid visual definitions are data-driven; resolving them after the
        // atlas upload means the model file can reference any packed sprite.
        let fluid_visuals = load_fluid_visuals(wm, block_textures);
        BlockManager {
            blocks,
            names,
            fluid_visuals,
            mesh_models: Default::default(),
        }
    }

    /// Publish one complete resource generation, preparing dense mesh data
    /// before chunk providers (including JNI critical regions) are sampled.
    pub fn set_block_manager(&self, manager: BlockManager) {
        let _ = manager.mesh_models();
        self.block_manager.store(Arc::new(Some(Arc::new(manager))));
    }

    pub fn bake_blocks<'a>(
        &self,
        wm: &WmRenderer,
        block_states: impl IntoIterator<Item = (impl AsRef<str>, &'a ResourcePath)>,
    ) {
        let manager = self.build_blocks(wm, block_states);
        self.set_block_manager(manager);
    }
}
