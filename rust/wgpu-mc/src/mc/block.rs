use crate::mc::chunk::RenderLayer;
use glam::{Mat3, Vec3, vec3};
use itertools::Itertools;
use minecraft_assets::api::ModelResolver;
use minecraft_assets::schemas;
use minecraft_assets::schemas::blockstates::ModelProperties;
use minecraft_assets::schemas::models::{BlockFace, Element};
use serde_derive::{Deserialize, Serialize};

use crate::mc::direction::Direction;
use crate::mc::resource::{ResourcePath, ResourceProvider};
use crate::render::texture_array::TextureArray;
use crate::texture::UV;

/// A block position: x, y, z
pub type BlockPos = (i32, u16, i32);

#[derive(Hash, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct BlockstateKey {
    /// An index into [BlockManager]
    pub block: u16,
    /// Used to quickly figure out which [ModelMesh] a [Block] should return without having to hash strings
    pub augment: u16,
}

impl BlockstateKey {
    pub fn pack(&self) -> u32 {
        ((self.block as u32) << 16) | (self.augment as u32)
    }
}

impl From<(u16, u16)> for BlockstateKey {
    fn from(tuple: (u16, u16)) -> Self {
        Self {
            block: tuple.0,
            augment: tuple.1,
        }
    }
}

impl From<u32> for BlockstateKey {
    fn from(int: u32) -> Self {
        Self::from(((int >> 16) as u16, (int & 0xffff) as u16))
    }
}

///The state of one block, describing which variant
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ChunkBlockState {
    Air,
    State(BlockstateKey),
}

impl ChunkBlockState {
    pub fn is_air(&self) -> bool {
        matches!(self, Self::Air)
    }
}

///Represents a vertex in a block mesh, including an additional UV offset index for animated textures.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlockMeshVertex {
    pub position: Vec3,
    pub tex_coords: [u16; 2],
}
#[derive(Debug, Clone, Copy)]
pub struct BlockModelFace {
    pub vertices: [BlockMeshVertex; 4],
    pub normal: Vec3,
    pub tint_index: i32,
    pub sprite_layer: u32,
    pub render_layer: RenderLayer,
    /// Effective `ambientocclusion` of the model this face came from.
    pub ambient_occlusion: bool,
}


/// Minecraft 26.3 allows model texture entries to be objects such as
/// `{ "sprite": "block/foo", "force_translucent": true }`. The
/// `minecraft-assets` schema still expects strings, so flatten those objects
/// to their sprite reference before deserializing. This is also used by
/// redstone dust and many modded models.
fn normalize_model_json(source: &str) -> String {
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(source) else {
        return source.to_string();
    };
    normalize_texture_values(&mut value);
    serde_json::to_string(&value).unwrap_or_else(|_| source.to_string())
}

fn normalize_texture_values(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::Object(textures)) = map.get_mut("textures") {
                for texture in textures.values_mut() {
                    if let Some(sprite) = texture
                        .as_object()
                        .and_then(|object| object.get("sprite"))
                        .and_then(|sprite| sprite.as_str())
                    {
                        *texture = serde_json::Value::String(sprite.to_string());
                    }
                }
            }
            for (key, child) in map.iter_mut() {
                if key == "texture" {
                    if let Some(sprite) = child
                        .as_object()
                        .and_then(|object| object.get("sprite"))
                        .and_then(|sprite| sprite.as_str())
                    {
                        *child = serde_json::Value::String(sprite.to_string());
                    }
                }
                normalize_texture_values(child);
            }
        }
        serde_json::Value::Array(values) => {
            for child in values {
                normalize_texture_values(child);
            }
        }
        _ => {}
    }
}

fn recurse_model_parents(
    model: &schemas::Model,
    resource_provider: &dyn ResourceProvider,
    models: &mut Vec<ResourcePath>,
) {
    if let Some(parent_path_string) = &model.parent {
        let parent_path: ResourcePath = ResourcePath::from(parent_path_string)
            .prepend("models/")
            .append(".json");
        let Some(source) = resource_provider.get_string(&parent_path) else {
            log::warn!("missing parent model {}", parent_path.0);
            return;
        };
        let parent: schemas::Model = match serde_json::from_str(&normalize_model_json(&source)) {
            Ok(parent) => parent,
            Err(error) => {
                log::warn!("invalid parent model {}: {error}", parent_path.0);
                return;
            }
        };
        recurse_model_parents(&parent, resource_provider, models);
        models.push(parent_path);
    }
}

fn resolve_model(
    model: schemas::Model,
    resource_provider: &dyn ResourceProvider,
) -> schemas::Model {
    // Run ModelResolver even for parentless models: it resolves `#texture`
    // references in element faces, which simple models such as redstone dust
    // rely on. Returning early here left those faces unresolved.
    let mut parent_paths = Vec::new();
    recurse_model_parents(&model, resource_provider, &mut parent_paths);

    let parents: Vec<schemas::Model> = parent_paths
        .iter()
        .filter_map(|parent_path| {
            let source = resource_provider.get_string(parent_path)?;
            match serde_json::from_str(&normalize_model_json(&source)) {
                Ok(parent) => Some(parent),
                Err(error) => {
                    log::warn!("invalid parent model {}: {error}", parent_path.0);
                    None
                }
            }
        })
        .collect();

    let mut schema = ModelResolver::resolve_model([&model].into_iter().chain(parents.iter()));

    if let Some(textures) = &mut schema.textures {
        let copy = textures.clone();

        textures.iter_mut().for_each(|(_key, texture)| {
            if texture.reference().is_some() {
                match texture.resolve(&copy) {
                    Some(resolved) => texture.0 = resolved.to_string(),
                    None => log::warn!("unresolved texture reference {}", texture.0),
                }
            }
        })
    }

    schema
}

fn get_sprite_uv(
    face: &schemas::models::ElementFace,
    block_textures: &TextureArray,
) -> Option<(UV, u16)> {
    let uv = face.uv.unwrap_or([0.0, 0.0, 16.0, 16.0]).map(|x| x as u16);
    let texture_path = ResourcePath::from(&face.texture.0);
    block_textures.get_sprite(&texture_path.0).map(|sprite| {
        let tw = (sprite.width, sprite.height);
        let uv = [
            (uv[0] as u32 * sprite.width as u32 / 16) as u16,
            (uv[1] as u32 * sprite.height as u32 / 16) as u16,
            (uv[2] as u32 * sprite.width as u32 / 16) as u16,
            (uv[3] as u32 * sprite.height as u32 / 16) as u16,
        ];
        let uvs = match face.rotation {
            0 => ((uv[0], uv[1]), (uv[2], uv[3])),
            90 => ((tw.1 - uv[1], uv[0]), (tw.1 - uv[3], uv[2])),
            180 => ((tw.0 - uv[0], tw.1 - uv[1]), (tw.0 - uv[2], tw.1 - uv[3])),
            270 => ((uv[1], tw.0 - uv[0]), (uv[3], tw.0 - uv[2])),
            _ => unreachable!(),
        };
        (((uvs.0.0, uvs.0.1), (uvs.1.0, uvs.1.1)), sprite.index)
    })
}

fn sprite_render_layer(sprite: &str, textures: &TextureArray) -> RenderLayer {
    let path = ResourcePath::from(sprite);
    textures
        .get_sprite(&path.0)
        .map_or(RenderLayer::Solid, |sprite| sprite.render_layer)
}

pub struct RenderSettings {
    pub opaque: bool,
}

/// TODO: Use actual error handling library
#[derive(Debug)]
pub enum MeshBakeError {
    UnresolvedTextureReference(String),
    UnresolvedResourcePath(ResourcePath),
    JsonError(serde_json::Error),
}

/// A block model which has been baked into a mesh and is ready for rendering
#[derive(Debug)]
pub struct ModelMesh {
    pub north: Vec<BlockModelFace>,
    pub south: Vec<BlockModelFace>,
    pub west: Vec<BlockModelFace>,
    pub east: Vec<BlockModelFace>,
    pub up: Vec<BlockModelFace>,
    pub down: Vec<BlockModelFace>,
    pub any: Vec<BlockModelFace>,
    /// Six cull bits per render layer: bit `layer * 6 + direction`.
    pub cull: u32,
    pub layer: RenderLayer,
}

struct FaceMetrics {
    uv: UV,
    layer: u16,
    tint_index: i32,
    render_layer: RenderLayer,
}
fn get_face_data(
    element: &Element,
    face: BlockFace,
    block_textures: &TextureArray,
) -> Option<FaceMetrics> {
    element.faces.get(&face).as_ref().and_then(|tex| {
        get_sprite_uv(tex, block_textures).map(|(uv, layer)| FaceMetrics {
            uv,
            layer,
            tint_index: tex.tint_index,
            render_layer: sprite_render_layer(&tex.texture.0, block_textures),
        })
    })
}

impl ModelMesh {
    pub fn bake<'a>(
        model_properties: impl IntoIterator<Item = &'a ModelProperties>,
        resource_provider: &dyn ResourceProvider,
        block_textures: &TextureArray,
    ) -> Result<Self, MeshBakeError> {
        let mesh = model_properties
            .into_iter()
            .map(|model_properties: &ModelProperties| {
                let model_resource_path = ResourcePath::from(&model_properties.model)
                    .prepend("models/")
                    .append(".json");

                //Recursively resolve the model using it's parents if it has any
                let model: schemas::Model = resolve_model(
                    //Parse the JSON into the model schema
                    serde_json::from_str(&normalize_model_json(
                        //Get the model JSON
                        &resource_provider
                            .get_string(&model_resource_path)
                            .ok_or_else(|| {
                                MeshBakeError::UnresolvedResourcePath(model_resource_path)
                            })?,
                    ))
                    .map_err(MeshBakeError::JsonError)?,
                    resource_provider,
                );
                let ambient_occlusion = model.ambient_occlusion.unwrap_or(true);
                if let Some(textures) = model.textures {
                    //Make sure the textures in the model are fully resolved with no references
                    if let Some(reference) = textures
                        .iter()
                        .find(|(_key, value)| value.reference().is_some())
                    {
                        return Err(MeshBakeError::UnresolvedTextureReference(format!(
                            "key: {} value: {:?}",
                            reference.0, reference.1
                        )));
                    }

                    let unallocated_textures: Vec<ResourcePath> = textures
                        .iter()
                        .filter_map(|(_, texture)| {
                            let texture_id: ResourcePath = (&texture.0).into();
                            if block_textures.get_sprite(&texture_id.0).is_none() {
                                Some(texture_id)
                            } else {
                                None
                            }
                        })
                        .collect();

                    let unallocated_textures: Vec<(ResourcePath, Vec<u8>, Option<Vec<u8>>)> =
                        unallocated_textures
                            .iter()
                            .filter_map(|path| {
                                let png = path.prepend("textures/").append(".png");
                                let bytes = resource_provider.get_bytes(&png)?;
                                let mcmeta = resource_provider
                                    .get_bytes(&png.append(".mcmeta"))
                                    .filter(|bytes| !bytes.is_empty());
                                Some((path.clone(), bytes, mcmeta))
                            })
                            .collect();

                    if !unallocated_textures.is_empty() {
                        block_textures.allocate(unallocated_textures.iter().map(
                            |(path, data, mcmeta)| (path, data, mcmeta.as_deref()),
                        ));
                    }
                };

                Ok(model
                    .elements
                    .iter()
                    .flatten()
                    .flat_map(|element| {
                        //Face textures
                        let north = get_face_data(element, BlockFace::North, block_textures);
                        let east = get_face_data(element, BlockFace::East, block_textures);
                        let south = get_face_data(element, BlockFace::South, block_textures);
                        let west = get_face_data(element, BlockFace::West, block_textures);
                        let up = get_face_data(element, BlockFace::Up, block_textures);
                        let down = get_face_data(element, BlockFace::Down, block_textures);

                        let rot = &element.rotation;
                        let matrix = match rot.axis {
                            schemas::models::Axis::X => {
                                Mat3::from_rotation_x(rot.angle.to_radians())
                            }
                            schemas::models::Axis::Y => {
                                Mat3::from_rotation_y(rot.angle.to_radians())
                            }
                            schemas::models::Axis::Z => {
                                Mat3::from_rotation_z(rot.angle.to_radians())
                            }
                        };
                        let vec_origin = Vec3::from_array(rot.origin) / 16.0;
                        // Blockstate rotations may be negative or above 360
                        // (mods commonly use -90); vanilla normalizes them.
                        let model_x = model_properties.x.rem_euclid(360);
                        let model_y = model_properties.y.rem_euclid(360);

                        let vertex_transform = |v: Vec3| {
                            let v = match model_x {
                                0 => v,
                                90 => vec3(v.x, 1.0 - v.z, v.y),
                                180 => vec3(v.x, 1.0 - v.y, 1.0 - v.z),
                                270 => vec3(v.x, v.z, 1.0 - v.y),
                                _ => panic!("invalid x rotation {}", model_properties.x),
                            };
                            let v = matrix * (v - vec_origin) + vec_origin;

                            match model_y {
                                0 => v,
                                90 => vec3(1.0 - v.z, v.y, v.x),
                                180 => vec3(1.0 - v.x, v.y, 1.0 - v.z),
                                270 => vec3(v.z, v.y, 1.0 - v.x),
                                _ => panic!("invalid y rotation {}", model_properties.y),
                            }
                        };

                        let p000 = vertex_transform(vec3(
                            element.from[0] / 16.0,
                            element.from[1] / 16.0,
                            element.from[2] / 16.0,
                        ));
                        let p001 = vertex_transform(vec3(
                            element.from[0] / 16.0,
                            element.from[1] / 16.0,
                            element.to[2] / 16.0,
                        ));
                        let p010 = vertex_transform(vec3(
                            element.from[0] / 16.0,
                            element.to[1] / 16.0,
                            element.from[2] / 16.0,
                        ));
                        let p011 = vertex_transform(vec3(
                            element.from[0] / 16.0,
                            element.to[1] / 16.0,
                            element.to[2] / 16.0,
                        ));
                        let p100 = vertex_transform(vec3(
                            element.to[0] / 16.0,
                            element.from[1] / 16.0,
                            element.from[2] / 16.0,
                        ));
                        let p101 = vertex_transform(vec3(
                            element.to[0] / 16.0,
                            element.from[1] / 16.0,
                            element.to[2] / 16.0,
                        ));
                        let p110 = vertex_transform(vec3(
                            element.to[0] / 16.0,
                            element.to[1] / 16.0,
                            element.from[2] / 16.0,
                        ));
                        let p111 = vertex_transform(vec3(
                            element.to[0] / 16.0,
                            element.to[1] / 16.0,
                            element.to[2] / 16.0,
                        ));

                        let mut faces = vec![];

                        let extend_faces =
                            |faces: &mut Vec<BlockModelFace>,
                             face_metrics: Option<FaceMetrics>,
                             positions: [Vec3; 4],
                             normal: Vec3| {
                                faces.extend(face_metrics.map(|face| BlockModelFace {
                                    vertices: [
                                        BlockMeshVertex {
                                            position: positions[0],
                                            tex_coords: [face.uv.1.0, face.uv.1.1],
                                        },
                                        BlockMeshVertex {
                                            position: positions[1],
                                            tex_coords: [face.uv.1.0, face.uv.0.1],
                                        },
                                        BlockMeshVertex {
                                            position: positions[2],
                                            tex_coords: [face.uv.0.0, face.uv.0.1],
                                        },
                                        BlockMeshVertex {
                                            position: positions[3],
                                            tex_coords: [face.uv.0.0, face.uv.1.1],
                                        },
                                    ],
                                    normal,
                                    tint_index: face.tint_index,
                                    sprite_layer: face.layer as u32,
                                    render_layer: face.render_layer,
                                    ambient_occlusion,
                                }));
                            };

                        extend_faces(
                            &mut faces,
                            south,
                            [p101, p111, p011, p001],
                            vec3(0.0, 0.0, 1.0),
                        );
                        extend_faces(
                            &mut faces,
                            west,
                            [p001, p011, p010, p000],
                            vec3(-1.0, 0.0, 0.0),
                        );
                        extend_faces(
                            &mut faces,
                            north,
                            [p000, p010, p110, p100],
                            vec3(0.0, 0.0, -1.0),
                        );
                        extend_faces(
                            &mut faces,
                            east,
                            [p100, p110, p111, p101],
                            vec3(1.0, 0.0, 0.0),
                        );
                        extend_faces(
                            &mut faces,
                            up,
                            [p010, p011, p111, p110],
                            vec3(0.0, 1.0, 0.0),
                        );
                        extend_faces(
                            &mut faces,
                            down,
                            [p000, p100, p101, p001],
                            vec3(0.0, -1.0, 0.0),
                        );

                        faces
                    })
                    .collect::<Vec<BlockModelFace>>())
            })
            .flatten_ok()
            .collect::<Result<Vec<BlockModelFace>, MeshBakeError>>()?;
        let mut result = Self {
            layer: RenderLayer::Solid,
            north: vec![],
            south: vec![],
            west: vec![],
            east: vec![],
            up: vec![],
            down: vec![],
            any: vec![],
            cull: 0,
        };
        mesh.iter().for_each(|face| {
            let full_face = (face.vertices[0].position.fract() == vec3(0.0, 0.0, 0.0)
                && face.vertices[1].position.fract() == vec3(0.0, 0.0, 0.0)
                && face.vertices[2].position.fract() == vec3(0.0, 0.0, 0.0)
                && face.vertices[3].position.fract() == vec3(0.0, 0.0, 0.0))
                as u32;
            let layer_offset = face.render_layer as u32 * 6;
            if face.vertices[0].position.x == 0.0
                && face.vertices[1].position.x == 0.0
                && face.vertices[2].position.x == 0.0
            {
                result.west.push(*face);
                result.cull |= full_face << (Direction::West as u32 + layer_offset);
            } else if face.vertices[0].position.x == 1.0
                && face.vertices[1].position.x == 1.0
                && face.vertices[2].position.x == 1.0
            {
                result.east.push(*face);
                result.cull |= full_face << (Direction::East as u32 + layer_offset);
            } else if face.vertices[0].position.y == 0.0
                && face.vertices[1].position.y == 0.0
                && face.vertices[2].position.y == 0.0
            {
                result.down.push(*face);
                result.cull |= full_face << (Direction::Down as u32 + layer_offset);
            } else if face.vertices[0].position.y == 1.0
                && face.vertices[1].position.y == 1.0
                && face.vertices[2].position.y == 1.0
            {
                result.up.push(*face);
                result.cull |= full_face << (Direction::Up as u32 + layer_offset);
            } else if face.vertices[0].position.z == 0.0
                && face.vertices[1].position.z == 0.0
                && face.vertices[2].position.z == 0.0
            {
                result.north.push(*face);
                result.cull |= full_face << (Direction::North as u32 + layer_offset);
            } else if face.vertices[0].position.z == 1.0
                && face.vertices[1].position.z == 1.0
                && face.vertices[2].position.z == 1.0
            {
                result.south.push(*face);
                result.cull |= full_face << (Direction::South as u32 + layer_offset);
            } else {
                result.any.push(*face);
            }
        });
        Ok(result)
    }
}
