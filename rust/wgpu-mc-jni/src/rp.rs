//! Renderpearl backend bridge.
//!
//! The host (Minecraft 26.3) speaks Renderpearl, not Blaze3D. This module accepts a
//! compact, versioned binary description from the Java bridge and records the
//! corresponding wgpu state. It is deliberately separate from the engine's own
//! `RenderGraph`; the engine remains the source of truth for its own pipelines.

use std::borrow::Cow;
use std::ffi::c_void;
use std::io::{Cursor, Read};

use byteorder::{LittleEndian, ReadBytesExt};
use serde::Deserialize;

use wgpu_mc::WmRenderer;
use wgpu_mc::wgpu;

const PIPELINE_MAGIC: u32 = 0x504D5750; // "PWMP"
const PASS_MAGIC: u32 = 0x53535750; // "PWSS"

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct RpFormat(u32);

impl RpFormat {
    fn texture(self) -> wgpu::TextureFormat {
        use wgpu::TextureFormat as F;
        match self.0 {
            0 => F::R8Unorm,
            1 => F::R8Snorm,
            2 => F::Rg8Unorm,
            3 => F::Rg8Snorm,
            4 => F::Rgba8Unorm,
            5 => F::Rgba8Snorm,
            6 => F::Rgba8Unorm,
            7 => F::Rgba8Snorm,
            8 => F::R16Unorm,
            9 => F::R16Snorm,
            10 => F::Rg16Unorm,
            11 => F::Rg16Snorm,
            12 => F::Rgba16Unorm,
            13 => F::Rgba16Snorm,
            14 => F::Rgba16Unorm,
            15 => F::Rgba16Snorm,
            16 => F::R8Uint,
            17 => F::R8Sint,
            18 => F::Rg8Uint,
            19 => F::Rg8Sint,
            20 => F::Rgba8Uint,
            21 => F::Rgba8Sint,
            22 => F::Rgba8Uint,
            23 => F::Rgba8Sint,
            24 => F::R16Uint,
            25 => F::R16Sint,
            26 => F::Rg16Uint,
            27 => F::Rg16Sint,
            28 => F::Rgba16Uint,
            29 => F::Rgba16Sint,
            30 => F::Rgba16Uint,
            31 => F::Rgba16Sint,
            32 => F::R32Uint,
            33 => F::R32Sint,
            34 => F::Rg32Uint,
            35 => F::Rg32Sint,
            36 => F::Rgba32Uint,
            37 => F::Rgba32Sint,
            38 => F::Rgba32Uint,
            39 => F::Rgba32Sint,
            40 => F::R16Float,
            41 => F::Rg16Float,
            42 => F::Rgba16Float,
            43 => F::Rgba16Float,
            44 => F::R32Float,
            45 => F::Rg32Float,
            46 => F::Rgba32Float,
            47 => F::Rgba32Float,
            48 => F::Rgb10a2Unorm,
            49 => F::Rgb10a2Uint,
            50 => F::Rg11b10Ufloat,
            51 => F::Depth32Float,
            52 => F::Depth32FloatStencil8,
            53 => F::Depth24PlusStencil8,
            54 => F::Depth16Unorm,
            55 => F::Stencil8,
            other => panic!("unsupported Renderpearl format ordinal {other}"),
        }
    }

    fn vertex(self) -> wgpu::VertexFormat {
        use wgpu::VertexFormat as F;
        match self.0 {
            0 => F::Unorm8,
            1 => F::Snorm8,
            2 => F::Unorm8x2,
            3 => F::Snorm8x2,
            4 => F::Unorm8x4,
            5 => F::Snorm8x4,
            6 => F::Unorm8x4,
            7 => F::Snorm8x4,
            8 => F::Unorm16,
            9 => F::Snorm16,
            10 => F::Unorm16x2,
            11 => F::Snorm16x2,
            12 => F::Unorm16x4,
            13 => F::Snorm16x4,
            14 => F::Unorm16x4,
            15 => F::Snorm16x4,
            16 => F::Uint8,
            17 => F::Sint8,
            18 => F::Uint8x2,
            19 => F::Sint8x2,
            20 => F::Uint8x4,
            21 => F::Sint8x4,
            22 => F::Uint8x4,
            23 => F::Sint8x4,
            24 => F::Uint16,
            25 => F::Sint16,
            26 => F::Uint16x2,
            27 => F::Sint16x2,
            28 => F::Uint16x4,
            29 => F::Sint16x4,
            30 => F::Uint16x4,
            31 => F::Sint16x4,
            32 => F::Uint32,
            33 => F::Sint32,
            34 => F::Uint32x2,
            35 => F::Sint32x2,
            36 => F::Uint32x3,
            37 => F::Sint32x3,
            38 => F::Uint32x4,
            39 => F::Sint32x4,
            40 => F::Float16,
            41 => F::Float16x2,
            42 => F::Float16x4,
            43 => F::Float16x4,
            44 => F::Float32,
            45 => F::Float32x2,
            46 => F::Float32x3,
            47 => F::Float32x4,
            other => panic!("unsupported Renderpearl vertex format ordinal {other}"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UniformKind {
    Uniform,
    TexelBuffer,
    Sampler,
}

#[derive(Copy, Clone, Debug)]
enum BindingKind {
    Buffer { binding: u32 },
    Texture { texture: u32, sampler: u32 },
}

pub struct RpPipeline {
    name: String,
    with_depth: Option<wgpu::RenderPipeline>,
    without_depth: Option<wgpu::RenderPipeline>,
    bind_group_layouts: Vec<wgpu::BindGroupLayout>,
    bindings: Vec<Option<(u32, BindingKind)>>,
    push_size: u32,
}

#[derive(Clone)]
enum UniformValue {
    Buffer {
        buffer: wgpu::Buffer,
        offset: u64,
        size: u64,
    },
    Texture {
        view: wgpu::TextureView,
        sampler: wgpu::Sampler,
    },
}

pub struct RpRenderPass {
    pass: wgpu::RenderPass<'static>,
    has_depth: bool,
    pipeline: Option<*const RpPipeline>,
    uniforms: Vec<Option<UniformValue>>,
    bind_groups: Vec<Option<wgpu::BindGroup>>,
    dirty: bool,
    index_format: wgpu::IndexFormat,
    viewport: Option<[f32; 4]>,
    scissor: Option<[u32; 4]>,
}

fn read_bool(cursor: &mut Cursor<&[u8]>) -> bool {
    cursor.read_u8().unwrap() != 0
}

fn read_string(cursor: &mut Cursor<&[u8]>) -> String {
    let len = cursor.read_u32::<LittleEndian>().unwrap() as usize;
    let mut bytes = vec![0; len];
    cursor.read_exact(&mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn read_bytes(cursor: &mut Cursor<&[u8]>) -> Vec<u8> {
    let len = cursor.read_u32::<LittleEndian>().unwrap() as usize;
    let mut bytes = vec![0; len];
    cursor.read_exact(&mut bytes).unwrap();
    bytes
}

/// One-shot log of a host pipeline's depth state, to confirm the depth convention
/// of the pass the engine terrain records into (reversed-Z uses GREATER + clear 0).
fn log_depth_state_once(name: &str, test: u32, write: bool) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        log::info!("host pipeline depth state: name={name} test={test} write={write}");
    }
}

/// `WGPU_MC_NO_DEPTH=1` disables depth testing for every pipeline; any other
/// non-empty value disables it only for pipelines whose name contains it
/// (case-insensitive), e.g. `WGPU_MC_NO_DEPTH=item`.
fn no_depth_for(name: &str) -> bool {
    match std::env::var("WGPU_MC_NO_DEPTH") {
        Ok(value) if value == "1" => true,
        Ok(value) if !value.is_empty() => {
            name.to_ascii_lowercase()
                .contains(&value.to_ascii_lowercase())
        }
        _ => false,
    }
}

/// `WGPU_MC_NO_CULL=1` disables culling for every pipeline; any other non-empty
/// value disables it only for pipelines whose name contains it.
fn no_cull_for(name: &str) -> bool {
    match std::env::var("WGPU_MC_NO_CULL") {
        Ok(value) if value == "1" => true,
        Ok(value) if !value.is_empty() => {
            name.to_ascii_lowercase()
                .contains(&value.to_ascii_lowercase())
        }
        _ => false,
    }
}

fn map_compare(value: u32) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    match value {
        0 => C::Always,
        1 => C::Less,
        2 => C::LessEqual,
        3 => C::Equal,
        4 => C::NotEqual,
        5 => C::GreaterEqual,
        6 => C::Greater,
        7 => C::Never,
        other => panic!("unsupported compare op {other}"),
    }
}

fn map_blend_factor(value: u32) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as F;
    match value {
        0 => F::Constant,
        1 => F::Constant,
        2 => F::DstAlpha,
        3 => F::Dst,
        4 => F::One,
        5 => F::OneMinusConstant,
        6 => F::OneMinusConstant,
        7 => F::OneMinusDstAlpha,
        8 => F::OneMinusDst,
        9 => F::OneMinusSrcAlpha,
        10 => F::OneMinusSrc,
        11 => F::SrcAlpha,
        12 => F::SrcAlphaSaturated,
        13 => F::Src,
        14 => F::Zero,
        other => panic!("unsupported blend factor {other}"),
    }
}

fn map_blend_op(value: u32) -> wgpu::BlendOperation {
    use wgpu::BlendOperation as O;
    match value {
        0 => O::Add,
        1 => O::Subtract,
        2 => O::ReverseSubtract,
        3 => O::Min,
        4 => O::Max,
        other => panic!("unsupported blend op {other}"),
    }
}

fn map_topology(value: u32) -> wgpu::PrimitiveTopology {
    use wgpu::PrimitiveTopology as T;
    match value {
        0 | 1 => T::LineList,
        2 => T::LineStrip,
        3 => T::PointList,
        4 | 7 => T::TriangleList,
        5 => T::TriangleStrip,
        6 => T::TriangleList, // wgpu has no fan; callers must expand
        other => panic!("unsupported topology {other}"),
    }
}

fn map_polygon(value: u32) -> wgpu::PolygonMode {
    match value {
        0 => wgpu::PolygonMode::Fill,
        1 => wgpu::PolygonMode::Line,
        other => panic!("unsupported polygon mode {other}"),
    }
}

fn map_write_mask(value: u32) -> wgpu::ColorWrites {
    let mut writes = wgpu::ColorWrites::empty();
    if value & 1 != 0 {
        writes |= wgpu::ColorWrites::RED;
    }
    if value & 2 != 0 {
        writes |= wgpu::ColorWrites::GREEN;
    }
    if value & 4 != 0 {
        writes |= wgpu::ColorWrites::BLUE;
    }
    if value & 8 != 0 {
        writes |= wgpu::ColorWrites::ALPHA;
    }
    writes
}

fn map_blend(
    src_color: u32,
    dst_color: u32,
    color_op: u32,
    src_alpha: u32,
    dst_alpha: u32,
    alpha_op: u32,
) -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: map_blend_factor(src_color),
            dst_factor: map_blend_factor(dst_color),
            operation: map_blend_op(color_op),
        },
        alpha: wgpu::BlendComponent {
            src_factor: map_blend_factor(src_alpha),
            dst_factor: map_blend_factor(dst_alpha),
            operation: map_blend_op(alpha_op),
        },
    }
}

#[derive(Clone, Debug)]
enum RefKind {
    Buffer,
    Texture,
    Sampler,
    Combined,
}

#[derive(Clone, Debug)]
struct Reflected {
    name: String,
    set: u32,
    binding: u32,
    kind: RefKind,
    dim: Option<wgpu::TextureViewDimension>,
}

fn reflect_spirv(bytes: &[u8]) -> Vec<Reflected> {
    let Some(words) = spirv_words(bytes) else {
        return Vec::new();
    };
    let mut names = std::collections::HashMap::new();
    let mut decorations: std::collections::HashMap<u32, (Option<u32>, Option<u32>)> =
        std::collections::HashMap::new();
    let mut types = std::collections::HashMap::new();
    let mut pointers = std::collections::HashMap::new();
    let mut image_dims = std::collections::HashMap::new();
    let mut sampled_dims = std::collections::HashMap::new();
    let mut variables = Vec::new();

    let mut index = 5;
    while index < words.len() {
        let word_count = (words[index] >> 16) as usize;
        let opcode = words[index] & 0xffff;
        if word_count == 0 || index + word_count > words.len() {
            break;
        }
        let operands = &words[index + 1..index + word_count];
        match opcode {
            5 if operands.len() >= 2 => {
                let id = operands[0];
                let bytes = operands[1..]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|byte| *byte != 0)
                    .collect::<Vec<u8>>();
                if let Ok(name) = String::from_utf8(bytes) {
                    names.insert(id, name);
                }
            }
            71 if operands.len() >= 3 => {
                let id = operands[0];
                let decoration = operands[1];
                let value = operands[2];
                let entry = decorations.entry(id).or_insert((None, None));
                match decoration {
                    33 => entry.1 = Some(value),
                    34 => entry.0 = Some(value),
                    _ => {}
                }
            }
            25 | 26 | 27 => {
                // OpTypeImage / OpTypeSampler / OpTypeSampledImage
                if let Some(&id) = operands.first() {
                    types.insert(
                        id,
                        match opcode {
                            25 => RefKind::Texture,
                            26 => RefKind::Sampler,
                            _ => RefKind::Combined,
                        },
                    );
                    if opcode == 25 {
                        let dim = operands.get(2).copied().unwrap_or(1);
                        image_dims.insert(id, dim);
                    } else if opcode == 27 {
                        if let Some(&image) = operands.get(1) {
                            if let Some(&dim) = image_dims.get(&image) {
                                sampled_dims.insert(id, dim);
                            }
                        }
                    }
                }
            }
            30 => {
                // OpTypeStruct
                if let Some(&id) = operands.first() {
                    types.insert(id, RefKind::Buffer);
                }
            }
            32 if operands.len() >= 3 => {
                // OpTypePointer: result id, storage class, pointee
                pointers.insert(operands[0], (operands[1], operands[2]));
            }
            59 if operands.len() >= 3 => {
                // OpVariable: result type, result id, storage class
                variables.push((operands[1], operands[0], operands[2]));
            }
            _ => {}
        }
        index += word_count;
    }

    let mut result = Vec::new();
    for (id, variable_type, storage) in variables {
        let name = names
            .get(&id)
            .filter(|name| !name.is_empty())
            .cloned()
            .or_else(|| {
                pointers
                    .get(&variable_type)
                    .and_then(|(_, pointee)| names.get(pointee))
                    .filter(|name| !name.is_empty())
                    .cloned()
            });
        let Some(name) = name else {
            continue;
        };
        let Some((set, Some(binding))) = decorations
            .get(&id)
            .map(|(set, binding)| (set.unwrap_or(0), *binding))
        else {
            continue;
        };
        let pointee = pointers.get(&variable_type).map(|(_, pointee)| *pointee);
        let kind = match storage {
            2 | 12 => RefKind::Buffer,
            0 => pointee
                .and_then(|pointee| types.get(&pointee))
                .cloned()
                .unwrap_or(RefKind::Texture),
            _ => continue,
        };
        let dim = pointee
            .and_then(|pointee| {
                sampled_dims
                    .get(&pointee)
                    .or_else(|| image_dims.get(&pointee))
            })
            .and_then(|dim| match dim {
                0 => Some(wgpu::TextureViewDimension::D1),
                1 => Some(wgpu::TextureViewDimension::D2),
                2 => Some(wgpu::TextureViewDimension::D3),
                3 => Some(wgpu::TextureViewDimension::Cube),
                _ => None,
            });
        result.push(Reflected {
            name,
            set,
            binding,
            kind,
            dim,
        });
    }
    result
}

fn spirv_words(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect(),
    )
}

fn decode_spirv(bytes: &[u8]) -> Option<naga::Module> {
    // shaderc emits debug instructions such as OpLine; naga's SPIR-V frontend
    // does not accept them. They carry no execution semantics, so strip them.
    let stripped = strip_spirv_debug_info(bytes);
    match naga::front::spv::parse_u8_slice(&stripped, &Default::default()) {
        Ok(module) => Some(module),
        Err(e) => {
            log::error!("failed to parse SPIR-V: {e}");
            None
        }
    }
}

fn spirv_glsl_source(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();

    let mut index = 5;
    while index < words.len() {
        let word_count = (words[index] >> 16) as usize;
        let opcode = words[index] & 0xffff;
        if word_count == 0 || index + word_count > words.len() {
            return None;
        }
        // OpSource: language, version, optional file id, optional source string.
        if opcode == 3 && word_count > 4 && matches!(words[index + 1], 1 | 2) {
            let source_words = &words[index + 4..index + word_count];
            let mut source = source_words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take_while(|byte| *byte != 0)
                .collect::<Vec<u8>>();
            if !source.is_empty() {
                if source.ends_with(&[0]) {
                    source.pop();
                }
                if let Ok(source) = String::from_utf8(source) {
                    return Some(source);
                }
            }
        }
        index += word_count;
    }
    None
}

fn strip_spirv_debug_info(bytes: &[u8]) -> Vec<u8> {
    const HEADER_WORDS: usize = 5;
    if bytes.len() < HEADER_WORDS * 4 || bytes.len() % 4 != 0 {
        return bytes.to_vec();
    }

    let words = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut output = Vec::with_capacity(words.len());
    output.extend_from_slice(&words[..HEADER_WORDS]);

    let mut index = HEADER_WORDS;
    while index < words.len() {
        let word_count = (words[index] >> 16) as usize;
        let opcode = words[index] & 0xffff;
        if word_count == 0 || index + word_count > words.len() {
            // Malformed input: let naga produce the useful error.
            return bytes.to_vec();
        }

        // naga's SPIR-V frontend rejects OpLine. Keep all other debug info so
        // instruction IDs remain valid.
        let is_debug = matches!(opcode, 8 | 317);
        if !is_debug {
            output.extend_from_slice(&words[index..index + word_count]);
        }
        index += word_count;
    }

    output
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<u8>>()
}

enum ShaderData {
    SpirV(Vec<u8>),
    Glsl { source: String, directives: String },
}


/// Convert between the jni crate's naga and the one re-exported by wgpu (the
/// two crate versions must not be mixed).
fn wgpu_stage(stage: naga::ShaderStage) -> wgpu_mc::wgpu::naga::ShaderStage {
    match stage {
        naga::ShaderStage::Vertex => wgpu_mc::wgpu::naga::ShaderStage::Vertex,
        naga::ShaderStage::Fragment => wgpu_mc::wgpu::naga::ShaderStage::Fragment,
        naga::ShaderStage::Compute => wgpu_mc::wgpu::naga::ShaderStage::Compute,
        // These stages never reach the GLSL path in this crate.
        _ => unreachable!("unsupported shader stage for GLSL"),
    }
}

struct ShaderSpec {
    stage: naga::ShaderStage,
    entry: String,
    data: ShaderData,
}

#[derive(Deserialize)]
struct JsonPipelineSpec {
    name: String,
    shaders: Vec<JsonShader>,
    vertex_buffers: Vec<JsonVertexBuffer>,
    attribs: Vec<JsonAttrib>,
    bind_groups: Vec<JsonBindGroup>,
    uniforms: Vec<JsonUniform>,
    push_constants: u32,
    depth: Option<JsonDepth>,
    polygon: u32,
    cull: bool,
    #[serde(default)]
    front_face: Option<String>,
    targets: Vec<Option<JsonTarget>>,
    topology: u32,
}

#[derive(Deserialize)]
struct JsonShader {
    stage: u32,
    entry: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    directives: String,
    #[serde(default)]
    spirv: Vec<u8>,
}

#[derive(Deserialize)]
struct JsonVertexBuffer {
    slot: u32,
    stride: u32,
    step_rate: u32,
}

#[derive(Deserialize)]
struct JsonAttrib {
    slot: u32,
    location: u32,
    offset: u32,
    format: u32,
}

#[derive(Deserialize)]
struct JsonBindGroup {
    set: u32,
    uniforms: Vec<JsonUniform>,
}

#[derive(Deserialize)]
struct JsonUniform {
    name: String,
    kind: u32,
}

#[derive(Deserialize)]
struct JsonDepth {
    write: bool,
    test: u32,
    bias_constant: f32,
    bias_slope: f32,
}

#[derive(Deserialize)]
struct JsonTarget {
    format: u32,
    write_mask: u32,
    blend: bool,
    #[serde(default)]
    src_color: u32,
    #[serde(default)]
    dst_color: u32,
    #[serde(default)]
    color_op: u32,
    #[serde(default)]
    src_alpha: u32,
    #[serde(default)]
    dst_alpha: u32,
    #[serde(default)]
    alpha_op: u32,
}

fn json_stage(value: u32) -> naga::ShaderStage {
    match value {
        0 => naga::ShaderStage::Vertex,
        1 => naga::ShaderStage::Fragment,
        other => panic!("unsupported shader stage {other}"),
    }
}

fn json_uniform_kind(value: u32) -> UniformKind {
    match value {
        0 => UniformKind::Uniform,
        1 => UniformKind::TexelBuffer,
        2 => UniformKind::Sampler,
        other => panic!("unsupported uniform kind {other}"),
    }
}

fn compile_json_pipeline(wm: &WmRenderer, spec: &[u8]) -> *mut c_void {
    let spec: JsonPipelineSpec = match serde_json::from_slice(spec) {
        Ok(spec) => spec,
        Err(error) => {
            log::error!("failed to parse host pipeline JSON: {error}");
            return std::ptr::null_mut();
        }
    };
    log::debug!("compiling host pipeline {}", spec.name);

    let mut reflected = std::collections::HashMap::new();
    for shader in &spec.shaders {
        for descriptor in reflect_spirv(&shader.spirv) {
            reflected.insert(descriptor.name.clone(), descriptor);
        }
    }

    let mut group_bindings = std::collections::HashMap::new();
    for group in &spec.bind_groups {
        let mut binding = 0;
        for uniform in &group.uniforms {
            let kind = json_uniform_kind(uniform.kind);
            group_bindings.insert(uniform.name.clone(), (group.set, binding, kind));
            binding += if kind == UniformKind::Sampler { 2 } else { 1 };
        }
    }

    // Source shaders are compiled through the engine's GLSL shim, which only
    // supports a single bind group. Flatten their sets. SPIR-V pipelines keep
    // their real descriptor sets.
    let source_path = spec.shaders.iter().all(|shader| shader.source.is_some());
    let mut descriptors = Vec::with_capacity(spec.uniforms.len());
    for uniform in &spec.uniforms {
        let kind = json_uniform_kind(uniform.kind);
        let descriptor = reflected
            .get(&uniform.name)
            .cloned()
            .or_else(|| {
                group_bindings
                    .get(&uniform.name)
                    .map(|(set, binding, kind)| Reflected {
                        name: uniform.name.clone(),
                        set: *set,
                        binding: *binding,
                        kind: match kind {
                            UniformKind::Uniform | UniformKind::TexelBuffer => RefKind::Buffer,
                            UniformKind::Sampler => RefKind::Combined,
                        },
                        dim: None,
                    })
            })
            .unwrap_or(Reflected {
                name: uniform.name.clone(),
                set: 0,
                binding: 0,
                kind: match kind {
                    UniformKind::Uniform | UniformKind::TexelBuffer => RefKind::Buffer,
                    UniformKind::Sampler => RefKind::Combined,
                },
                dim: None,
            });
        descriptors.push((kind, descriptor));
    }

    let max_set = if source_path {
        0
    } else {
        descriptors
            .iter()
            .map(|(_, descriptor)| descriptor.set)
            .max()
            .unwrap_or(0)
    };
    if max_set as usize + 1 > wm.gpu.device.limits().max_bind_groups as usize {
        log::error!(
            "pipeline {} needs {} bind groups, device limit is {}",
            spec.name,
            max_set + 1,
            wm.gpu.device.limits().max_bind_groups
        );
        return std::ptr::null_mut();
    }

    let mut bgl_entries: Vec<Vec<wgpu::BindGroupLayoutEntry>> =
        (0..=max_set).map(|_| Vec::new()).collect();
    let mut bindings: Vec<Option<(u32, BindingKind)>> = vec![None; descriptors.len()];
    let mut uniform_map = std::collections::HashMap::new();

    let mut next_binding = vec![0u32; max_set as usize + 1];
    let mut next_aux = vec![0u32; max_set as usize + 1];
    for (set, next) in next_aux.iter_mut().enumerate() {
        *next = descriptors
            .iter()
            .filter(|(_, descriptor)| descriptor.set as usize == set)
            .map(|(_, descriptor)| descriptor.binding)
            .max()
            .unwrap_or(0)
            + 1;
    }

    for (index, (kind, descriptor)) in descriptors.iter().enumerate() {
        let set = if source_path {
            0
        } else {
            descriptor.set as usize
        };
        let visible = wgpu::ShaderStages::VERTEX_FRAGMENT;
        match kind {
            UniformKind::Uniform | UniformKind::TexelBuffer => {
                let binding = if source_path {
                    next_binding[0]
                } else {
                    descriptor.binding
                };
                next_binding[set] = binding + 1;
                let ty = if *kind == UniformKind::TexelBuffer {
                    wgpu::BufferBindingType::Storage { read_only: true }
                } else {
                    wgpu::BufferBindingType::Uniform
                };
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: visible,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bindings[index] = Some((set as u32, BindingKind::Buffer { binding }));
                uniform_map.insert(descriptor.name.clone(), (set as u32, binding));
            }
            UniformKind::Sampler => {
                let texture = if source_path {
                    next_binding[0]
                } else {
                    next_aux[set]
                };
                let sampler = texture + 1;
                next_binding[set] = texture + 2;
                next_aux[set] = texture + 2;
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding: texture,
                    visibility: visible,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: descriptor.dim.unwrap_or(wgpu::TextureViewDimension::D2),
                        multisampled: false,
                    },
                    count: None,
                });
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding: sampler,
                    visibility: visible,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
                bindings[index] = Some((set as u32, BindingKind::Texture { texture, sampler }));
                uniform_map.insert(
                    format!("{}_wm_texshim", descriptor.name),
                    (set as u32, texture),
                );
                uniform_map.insert(
                    format!("{}_wm_sampler", descriptor.name),
                    (set as u32, sampler),
                );
            }
        }
    }

    let mut shader_specs = Vec::with_capacity(spec.shaders.len());
    for shader in &spec.shaders {
        let stage = json_stage(shader.stage);
        let data = if let Some(source) = &shader.source {
            ShaderData::Glsl {
                source: source.clone(),
                directives: shader.directives.clone(),
            }
        } else {
            ShaderData::SpirV(shader.spirv.clone())
        };
        shader_specs.push(ShaderSpec {
            stage,
            entry: shader.entry.clone(),
            data,
        });
    }

    let mut shader_modules: Vec<(naga::ShaderStage, String, wgpu::ShaderModule)> = Vec::new();
    for shader in shader_specs {
        let module = match shader.data {
            ShaderData::Glsl { source, directives } => {
                let mut source =
                    crate::shader_shim::resolve_includes(&source, &*wm.mc.resource_provider);
                // naga's GLSL frontend types `gl_VertexIndex`/`gl_InstanceIndex` as
                // unsigned; mixing them with integer literals (`& 7`, `>> 3`) fails
                // validation. `int(...)` is a no-op cast in GLSL.
                source = source
                    .replace("gl_VertexIndex", "int(gl_VertexIndex)")
                    .replace("gl_InstanceIndex", "int(gl_InstanceIndex)");
                let shimmed = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::shader_shim::shim_stage(
                        &source,
                        &directives,
                        shader.stage,
                        &uniform_map,
                        &spec.name,
                    )
                })) {
                    Ok(Ok(shimmed)) => shimmed,
                    Ok(Err(error)) => {
                        log::error!("failed to shim {}: {error}", spec.name);
                        return std::ptr::null_mut();
                    }
                    Err(_) => {
                        log::error!("shader shim panicked for {}", spec.name);
                        return std::ptr::null_mut();
                    }
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    wm.gpu
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(&spec.name),
                            source: wgpu::ShaderSource::Glsl {
                                shader: Cow::Owned(shimmed),
                                stage: wgpu_stage(shader.stage),
                                defines: &[],
                            },
                        })
                })) {
                    Ok(module) => module,
                    Err(_) => {
                        log::error!("failed to create shader module for {}", spec.name);
                        return std::ptr::null_mut();
                    }
                }
            }
            ShaderData::SpirV(bytes) => {
                let words = strip_spirv_debug_info(&bytes)
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect::<Vec<_>>();
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    wm.gpu
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(&spec.name),
                            source: wgpu::ShaderSource::SpirV(Cow::Owned(words)),
                        })
                })) {
                    Ok(module) => module,
                    Err(_) => {
                        log::error!("failed to create SPIR-V shader module for {}", spec.name);
                        return std::ptr::null_mut();
                    }
                }
            }
        };
        shader_modules.push((shader.stage, shader.entry, module));
    }

    let mut vertex_layouts = Vec::with_capacity(spec.vertex_buffers.len());
    for buffer in &spec.vertex_buffers {
        vertex_layouts.push((
            buffer.slot,
            wgpu::VertexBufferLayout {
                array_stride: buffer.stride as u64,
                step_mode: if buffer.step_rate == 0 {
                    wgpu::VertexStepMode::Vertex
                } else {
                    wgpu::VertexStepMode::Instance
                },
                attributes: &[],
            },
        ));
    }
    for (slot, layout) in vertex_layouts.iter_mut() {
        let attrs: Vec<wgpu::VertexAttribute> = spec
            .attribs
            .iter()
            .filter(|attrib| attrib.slot == *slot)
            .map(|attrib| wgpu::VertexAttribute {
                format: RpFormat(attrib.format).vertex(),
                offset: attrib.offset as u64,
                shader_location: attrib.location,
            })
            .collect();
        layout.attributes = Box::leak(attrs.into_boxed_slice());
    }
    let max_slot = vertex_layouts
        .iter()
        .map(|(slot, _)| *slot)
        .max()
        .unwrap_or(0);
    let mut slots: Vec<Option<wgpu::VertexBufferLayout>> = (0..=max_slot).map(|_| None).collect();
    for (slot, layout) in vertex_layouts {
        slots[slot as usize] = Some(layout);
    }

    let bind_group_layouts: Vec<wgpu::BindGroupLayout> = bgl_entries
        .iter()
        .enumerate()
        .map(|(set, entries)| {
            wm.gpu
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("{} set {set}", spec.name)),
                    entries,
                })
        })
        .collect();
    let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
        bind_group_layouts.iter().map(Some).collect();
    let layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&spec.name),
            bind_group_layouts: &layout_refs,
            immediate_size: spec.push_constants,
        });

    let vertex_module = shader_modules
        .iter()
        .find(|(stage, _, _)| *stage == naga::ShaderStage::Vertex);
    let fragment_module = shader_modules
        .iter()
        .find(|(stage, _, _)| *stage == naga::ShaderStage::Fragment);
    let (Some((_, vertex_entry, vertex_module)), Some((_, fragment_entry, fragment_module))) =
        (vertex_module, fragment_module)
    else {
        log::error!("pipeline {} is missing a shader stage", spec.name);
        return std::ptr::null_mut();
    };

    let topology = map_topology(spec.topology);

    if let Some(depth) = spec.depth.as_ref() {
        log_depth_state_once(&spec.name, depth.test, depth.write);
    }
    let mut depth_state = spec.depth.as_ref().map(|depth| wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(depth.write),
        depth_compare: Some(map_compare(depth.test)),
        stencil: Default::default(),
        bias: wgpu::DepthBiasState {
            constant: depth.bias_constant as i32,
            slope_scale: depth.bias_slope,
            clamp: 0.0,
        },
    });
    if let Some(state) = depth_state.as_mut() {
        // wgpu rejects depth bias on non-triangle primitives.
        if !matches!(
            topology,
            wgpu::PrimitiveTopology::TriangleList | wgpu::PrimitiveTopology::TriangleStrip
        ) {
            state.bias = Default::default();
        }
        if no_depth_for(&spec.name) {
            state.depth_compare = Some(wgpu::CompareFunction::Always);
            state.depth_write_enabled = Some(false);
        }
    }

    let mut color_targets: Vec<Option<wgpu::ColorTargetState>> = Vec::new();
    for target in &spec.targets {
        color_targets.push(target.as_ref().map(|target| {
            let format = RpFormat(target.format).texture();
            let blendable = wm
                .gpu
                .adapter
                .get_texture_format_features(format)
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE);
            let blend = if target.blend && blendable {
                Some(map_blend(
                    target.src_color,
                    target.dst_color,
                    target.color_op,
                    target.src_alpha,
                    target.dst_alpha,
                    target.alpha_op,
                ))
            } else {
                if target.blend {
                    log::warn!("{}: {format:?} is not blendable; dropping blend", spec.name);
                }
                None
            };
            wgpu::ColorTargetState {
                format,
                blend,
                write_mask: map_write_mask(target.write_mask),
            }
        }));
    }

    if std::env::var_os("WGPU_MC_PIPE_LOG").is_some() {
        let targets: Vec<String> = color_targets
            .iter()
            .map(|target| match target {
                Some(target) => format!(
                    "{:?} write_mask={:?} blend={:?}",
                    target.format, target.write_mask, target.blend
                ),
                None => "none".to_string(),
            })
            .collect();
        let slots: Vec<_> = slots
            .iter()
            .map(|slot| {
                slot.as_ref().map(|slot| {
                    (
                        slot.array_stride,
                        slot.attributes
                            .iter()
                            .map(|a| (a.shader_location, a.offset, a.format))
                            .collect::<Vec<_>>(),
                    )
                })
            })
            .collect();
        log::info!(
            "pipeline {}: topology={topology:?} cull={} polygon={} targets={targets:?} depth={:?} slots={slots:?} bindings={}",
            spec.name,
            spec.cull,
            spec.polygon,
            depth_state,
            bindings.len(),
        );
    }

    // Minecraft's GL/Vulkan-style geometry is wound the opposite way from
    // Metal's default, so host pipelines opt into clockwise front faces.
    let front_face = match spec.front_face.as_deref() {
        Some("cw") => wgpu::FrontFace::Cw,
        _ => wgpu::FrontFace::Ccw,
    };
    let primitive = wgpu::PrimitiveState {
        topology,
        strip_index_format: None,
        front_face,
        cull_mode: if spec.cull && !no_cull_for(&spec.name) {
            Some(wgpu::Face::Back)
        } else {
            None
        },
        unclipped_depth: false,
        polygon_mode: map_polygon(spec.polygon),
        conservative: false,
    };

    let make = |depth_stencil: Option<wgpu::DepthStencilState>| {
        let scope = wm.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline =
            wm.gpu
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&spec.name),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: vertex_module,
                        entry_point: Some(vertex_entry),
                        compilation_options: Default::default(),
                        buffers: &slots,
                    },
                    primitive: primitive.clone(),
                    depth_stencil,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: fragment_module,
                        entry_point: Some(fragment_entry),
                        compilation_options: Default::default(),
                        targets: &color_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                });
        let error = futures::executor::block_on(scope.pop());
        if let Some(error) = error {
            log::warn!("pipeline {} failed validation: {error}", spec.name);
            None
        } else {
            Some(pipeline)
        }
    };

    let depth_compatible = depth_state.clone().unwrap_or(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: Default::default(),
        bias: Default::default(),
    });
    let with_depth = make(Some(depth_compatible));
    let without_depth = make(None);
    if with_depth.is_none() && without_depth.is_none() {
        log::error!("failed to create render pipeline for {}", spec.name);
        return std::ptr::null_mut();
    }

    Box::into_raw(Box::new(RpPipeline {
        name: spec.name,
        with_depth,
        without_depth,
        bind_group_layouts,
        bindings,
        push_size: spec.push_constants,
    })) as *mut c_void
}

/// Compile a Renderpearl pipeline description.
///
/// Returns a null pointer if the shaders cannot be compiled; the host treats that as
/// a failed pipeline.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_compile_pipeline(
    wm: &WmRenderer,
    spec: *const u8,
    spec_len: usize,
) -> *mut c_void {
    let spec = unsafe { std::slice::from_raw_parts(spec, spec_len) };
    if spec.first() == Some(&b'{') {
        return compile_json_pipeline(wm, spec);
    }
    let mut c = Cursor::new(spec);
    assert_eq!(c.read_u32::<LittleEndian>().unwrap(), PIPELINE_MAGIC);
    let _version = c.read_u16::<LittleEndian>().unwrap();
    let name = read_string(&mut c);

    let shader_count = c.read_u32::<LittleEndian>().unwrap();
    let mut shader_specs: Vec<ShaderSpec> = Vec::with_capacity(shader_count as usize);
    for _ in 0..shader_count {
        let stage = match c.read_u32::<LittleEndian>().unwrap() {
            0 => naga::ShaderStage::Vertex,
            1 => naga::ShaderStage::Fragment,
            other => panic!("unsupported shader stage {other}"),
        };
        let entry = read_string(&mut c);
        let kind = c.read_u8().unwrap();
        let data = if kind == 1 {
            ShaderData::Glsl {
                source: read_string(&mut c),
                directives: read_string(&mut c),
            }
        } else {
            ShaderData::SpirV(read_bytes(&mut c))
        };
        shader_specs.push(ShaderSpec { stage, entry, data });
    }

    let vbo_count = c.read_u32::<LittleEndian>().unwrap();
    let mut vertex_layouts = Vec::with_capacity(vbo_count as usize);
    for _ in 0..vbo_count {
        let slot = c.read_u32::<LittleEndian>().unwrap();
        let stride = c.read_u32::<LittleEndian>().unwrap();
        let step_rate = c.read_u32::<LittleEndian>().unwrap();
        vertex_layouts.push((
            slot,
            wgpu::VertexBufferLayout {
                array_stride: stride as u64,
                step_mode: if step_rate == 0 {
                    wgpu::VertexStepMode::Vertex
                } else {
                    wgpu::VertexStepMode::Instance
                },
                attributes: &[],
            },
        ));
    }

    let attrib_count = c.read_u32::<LittleEndian>().unwrap();
    let mut attribs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(attrib_count as usize);
    for _ in 0..attrib_count {
        attribs.push((
            c.read_u32::<LittleEndian>().unwrap(),
            c.read_u32::<LittleEndian>().unwrap(),
            c.read_u32::<LittleEndian>().unwrap(),
            c.read_u32::<LittleEndian>().unwrap(),
        ));
    }

    // Materialize vertex attributes now that we know the stride per slot.
    for (slot, layout) in vertex_layouts.iter_mut() {
        let attrs: Vec<wgpu::VertexAttribute> = attribs
            .iter()
            .filter(|(s, _, _, _)| s == slot)
            .map(|(_, location, offset, format)| wgpu::VertexAttribute {
                format: RpFormat(*format).vertex(),
                offset: *offset as u64,
                shader_location: *location,
            })
            .collect();
        // Leak the small attribute list; pipelines are cached for the process lifetime.
        layout.attributes = Box::leak(attrs.into_boxed_slice());
    }
    let max_slot = vertex_layouts
        .iter()
        .map(|(slot, _)| *slot)
        .max()
        .unwrap_or(0);
    let mut slots: Vec<Option<wgpu::VertexBufferLayout>> = (0..=max_slot).map(|_| None).collect();
    for (slot, layout) in vertex_layouts {
        slots[slot as usize] = Some(layout);
    }

    let set_count = c.read_u32::<LittleEndian>().unwrap();
    let mut uniform_names = Vec::new();
    let mut uniform_kinds = Vec::new();
    let mut java_sets = Vec::new();
    let mut java_bindings = Vec::new();
    for set in 0..set_count {
        let uniform_count = c.read_u32::<LittleEndian>().unwrap();
        let mut next_binding = 0u32;
        for _ in 0..uniform_count {
            let name = read_string(&mut c);
            let kind = match c.read_u32::<LittleEndian>().unwrap() {
                0 => UniformKind::Uniform,
                1 => UniformKind::TexelBuffer,
                2 => UniformKind::Sampler,
                other => panic!("unsupported uniform kind {other}"),
            };
            let _format = c.read_u32::<LittleEndian>().unwrap();
            uniform_names.push(name);
            uniform_kinds.push(kind);
            java_sets.push(set);
            java_bindings.push(next_binding);
            next_binding += if kind == UniformKind::Sampler { 2 } else { 1 };
        }
    }

    // SPIR-V has the real descriptor-set and binding decorations. Renderpearl's
    // flattened uniform list does not preserve that metadata, so recover it by
    // name from the shaders before constructing the pipeline layout.
    let mut reflected = std::collections::HashMap::new();
    for shader in &shader_specs {
        if let ShaderData::SpirV(bytes) = &shader.data {
            for descriptor in reflect_spirv(bytes) {
                reflected.insert(descriptor.name.clone(), descriptor);
            }
        }
    }

    let java_descriptors: Vec<Reflected> = uniform_names
        .iter()
        .enumerate()
        .map(|(index, name)| Reflected {
            name: name.clone(),
            set: java_sets[index],
            binding: java_bindings[index],
            kind: match uniform_kinds[index] {
                UniformKind::Uniform | UniformKind::TexelBuffer => RefKind::Buffer,
                UniformKind::Sampler => RefKind::Combined,
            },
            dim: None,
        })
        .collect();

    // If SPIR-V reflection is available, use it: it contains the real active
    // descriptor set/binding pairs. Otherwise fall back to the Renderpearl
    // flattened layout.
    let active_descriptors: Vec<(usize, Reflected)> = if reflected.is_empty() {
        java_descriptors.iter().cloned().enumerate().collect()
    } else {
        uniform_names
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                reflected
                    .get(name)
                    .cloned()
                    .map(|descriptor| (index, descriptor))
            })
            .collect()
    };

    let max_set = active_descriptors
        .iter()
        .map(|(_, descriptor)| descriptor.set)
        .max()
        .unwrap_or(0);
    let mut bgl_entries: Vec<Vec<wgpu::BindGroupLayoutEntry>> =
        (0..=max_set).map(|_| Vec::new()).collect();
    // Combined samplers need two wgpu bindings. Allocate their split bindings
    // above every real binding in the set so they cannot collide.
    let mut next_aux_binding: Vec<u32> = (0..=max_set)
        .map(|set| {
            active_descriptors
                .iter()
                .filter(|(_, descriptor)| descriptor.set == set as u32)
                .map(|(_, descriptor)| descriptor.binding)
                .max()
                .unwrap_or(0)
                + 1
        })
        .collect();
    let mut bindings: Vec<Option<(u32, BindingKind)>> = vec![None; uniform_names.len()];
    for (index, descriptor) in &active_descriptors {
        let set = descriptor.set as usize;
        match uniform_kinds[*index] {
            UniformKind::Uniform | UniformKind::TexelBuffer => {
                let ty = if uniform_kinds[*index] == UniformKind::TexelBuffer {
                    wgpu::BufferBindingType::Storage { read_only: true }
                } else {
                    wgpu::BufferBindingType::Uniform
                };
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding: descriptor.binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bindings[*index] = Some((
                    descriptor.set,
                    BindingKind::Buffer {
                        binding: descriptor.binding,
                    },
                ));
            }
            UniformKind::Sampler => {
                let texture_binding = next_aux_binding[set];
                let sampler_binding = texture_binding + 1;
                next_aux_binding[set] += 2;
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding: texture_binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: descriptor.dim.unwrap_or(wgpu::TextureViewDimension::D2),
                        multisampled: false,
                    },
                    count: None,
                });
                bgl_entries[set].push(wgpu::BindGroupLayoutEntry {
                    binding: sampler_binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
                bindings[*index] = Some((
                    descriptor.set,
                    BindingKind::Texture {
                        texture: texture_binding,
                        sampler: sampler_binding,
                    },
                ));
            }
        }
    }

    let captured_directives = read_string(&mut c);
    let mut uniform_map = std::collections::HashMap::new();
    for (index, name) in uniform_names.iter().enumerate() {
        let Some((set, binding)) = bindings[index] else {
            continue;
        };
        match (&uniform_kinds[index], binding) {
            (UniformKind::Sampler, BindingKind::Texture { texture, sampler }) => {
                uniform_map.insert(format!("{name}_wm_texshim"), (set, texture));
                uniform_map.insert(format!("{name}_wm_sampler"), (set, sampler));
            }
            (_, BindingKind::Buffer { binding }) => {
                uniform_map.insert(name.clone(), (set, binding));
            }
            _ => {}
        }
    }

    let mut shader_modules: Vec<(naga::ShaderStage, String, wgpu::ShaderModule)> = Vec::new();
    for shader in shader_specs {
        let module = match shader.data {
            ShaderData::SpirV(bytes) => {
                // Renderpearl already gives us Vulkan SPIR-V. Feed it to wgpu
                // directly instead of routing it through an extra parser.
                let direct = spirv_words(&strip_spirv_debug_info(&bytes)).and_then(|words| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        wm.gpu
                            .device
                            .create_shader_module(wgpu::ShaderModuleDescriptor {
                                label: Some(&format!("{name} shader")),
                                source: wgpu::ShaderSource::SpirV(Cow::Owned(words)),
                            })
                    }))
                    .ok()
                });

                if let Some(module) = direct {
                    module
                } else if let Some(source) = spirv_glsl_source(&bytes) {
                    // Some modules use features the SPIR-V frontend cannot ingest.
                    // Re-shim their embedded GLSL as a compatibility path.
                    let source =
                        crate::shader_shim::resolve_includes(&source, &*wm.mc.resource_provider);
                    let shimmed =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::shader_shim::shim_stage(&source, "", shader.stage, &uniform_map, &name)
                        })) {
                            Ok(Ok(shimmed)) => shimmed,
                            Ok(Err(error)) => {
                                log::error!("failed to shim SPIR-V shader for {name}: {error}");
                                return std::ptr::null_mut();
                            }
                            Err(_) => {
                                log::error!("SPIR-V shader shim panicked for {name}");
                                return std::ptr::null_mut();
                            }
                        };
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        wm.gpu
                            .device
                            .create_shader_module(wgpu::ShaderModuleDescriptor {
                                label: Some(&format!("{name} shader")),
                                source: wgpu::ShaderSource::Glsl {
                                    shader: Cow::Owned(shimmed),
                                    stage: wgpu_stage(shader.stage),
                                    defines: &[],
                                },
                            })
                    })) {
                        Ok(module) => module,
                        Err(_) => {
                            log::error!("failed to create shimmed SPIR-V module for {name}");
                            return std::ptr::null_mut();
                        }
                    }
                } else {
                    log::error!("failed to decode SPIR-V shader for {name}");
                    return std::ptr::null_mut();
                }
            }
            ShaderData::Glsl { source, directives } => {
                let source =
                    crate::shader_shim::resolve_includes(&source, &*wm.mc.resource_provider);
                let shimmed = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::shader_shim::shim_stage(
                        &source,
                        &directives,
                        shader.stage,
                        &uniform_map,
                        &name,
                    )
                })) {
                    Ok(Ok(shimmed)) => shimmed,
                    Ok(Err(error)) => {
                        log::error!("failed to shim shader for {name}: {error}");
                        return std::ptr::null_mut();
                    }
                    Err(_) => {
                        log::error!("shader shim panicked for {name}");
                        return std::ptr::null_mut();
                    }
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    wm.gpu
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some(&format!("{name} shader")),
                            source: wgpu::ShaderSource::Glsl {
                                shader: Cow::Owned(shimmed),
                                stage: wgpu_stage(shader.stage),
                                defines: &[],
                            },
                        })
                })) {
                    Ok(module) => module,
                    Err(_) => {
                        log::error!("failed to create GLSL shader module for {name}");
                        return std::ptr::null_mut();
                    }
                }
            }
        };
        shader_modules.push((shader.stage, shader.entry, module));
    }

    let push_size = c.read_u32::<LittleEndian>().unwrap();
    let has_depth = read_bool(&mut c);
    let depth_state = if has_depth {
        Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(read_bool(&mut c)),
            depth_compare: Some(map_compare(c.read_u32::<LittleEndian>().unwrap())),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: c.read_f32::<LittleEndian>().unwrap() as i32,
                slope_scale: c.read_f32::<LittleEndian>().unwrap(),
                clamp: 0.0,
            },
        })
    } else {
        None
    };
    let polygon = map_polygon(c.read_u32::<LittleEndian>().unwrap());
    let cull = read_bool(&mut c);
    let target_count = c.read_u32::<LittleEndian>().unwrap();
    let mut color_targets: Vec<Option<wgpu::ColorTargetState>> =
        Vec::with_capacity(target_count as usize);
    for _ in 0..target_count {
        let format = RpFormat(c.read_u32::<LittleEndian>().unwrap()).texture();
        let write_mask = map_write_mask(c.read_u32::<LittleEndian>().unwrap());
        let blend = if read_bool(&mut c) {
            let blend = Some(map_blend(
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
            ));
            // Metal (and some Vulkan drivers) cannot blend into float targets.
            // The OIT accumulate pipelines still need to exist, so drop the
            // blend state instead of failing the pipeline.
            if wm
                .gpu
                .adapter
                .get_texture_format_features(format)
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE)
            {
                blend
            } else {
                log::warn!("{name}: {format:?} is not blendable; dropping blend state");
                None
            }
        } else {
            None
        };
        color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend,
            write_mask,
        }));
    }
    let topology = map_topology(c.read_u32::<LittleEndian>().unwrap());

    let mut depth_state = depth_state;
    if no_depth_for(&name) {
        if let Some(state) = depth_state.as_mut() {
            state.depth_compare = Some(wgpu::CompareFunction::Always);
            state.depth_write_enabled = Some(false);
        }
    }
    if let Some(state) = depth_state.as_mut() {
        // wgpu rejects depth bias on non-triangle primitives.
        if !matches!(
            topology,
            wgpu::PrimitiveTopology::TriangleList | wgpu::PrimitiveTopology::TriangleStrip
        ) {
            state.bias = Default::default();
        }
    }

    let bind_group_layouts: Vec<wgpu::BindGroupLayout> = bgl_entries
        .iter()
        .enumerate()
        .map(|(set, entries)| {
            wm.gpu
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("{name} bind group layout {set}")),
                    entries,
                })
        })
        .collect();
    let bind_group_layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
        bind_group_layouts.iter().map(Some).collect();
    let layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{name} pipeline layout")),
            bind_group_layouts: &bind_group_layout_refs,
            immediate_size: push_size,
        });

    let vertex_module = shader_modules
        .iter()
        .find(|(stage, _, _)| *stage == naga::ShaderStage::Vertex);
    let fragment_module = shader_modules
        .iter()
        .find(|(stage, _, _)| *stage == naga::ShaderStage::Fragment);
    let (Some((_, vertex_entry, vertex_module)), Some((_, fragment_entry, fragment_module))) =
        (vertex_module, fragment_module)
    else {
        log::error!("pipeline {name} is missing a vertex or fragment shader");
        return std::ptr::null_mut();
    };

    if std::env::var_os("WGPU_MC_PIPE_LOG").is_some() {
        let targets: Vec<String> = color_targets
            .iter()
            .map(|target| match target {
                Some(target) => format!(
                    "{:?} write_mask={:?} blend={:?}",
                    target.format, target.write_mask, target.blend
                ),
                None => "none".to_string(),
            })
            .collect();
        log::info!(
            "pipeline {name}: topology={topology:?} cull={cull} polygon={polygon:?} targets={targets:?} depth={:?} slots={:?} bindings={}",
            depth_state,
            slots.iter().map(|slot| slot.as_ref().map(|slot| (slot.array_stride, slot.attributes.iter().map(|a| (a.shader_location, a.offset, a.format)).collect::<Vec<_>>()))).collect::<Vec<_>>(),
            bindings.len(),
        );
    }

    let primitive = wgpu::PrimitiveState {
        topology,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: if cull && !no_cull_for(&name) {
            Some(wgpu::Face::Back)
        } else {
            None
        },
        unclipped_depth: false,
        polygon_mode: polygon,
        conservative: false,
    };

    let make = |depth_stencil: Option<wgpu::DepthStencilState>, variant: &str| {
        let label = format!("{name} ({variant})");
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wm.gpu
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: vertex_module,
                        entry_point: Some(vertex_entry),
                        compilation_options: Default::default(),
                        buffers: &slots,
                    },
                    primitive: primitive.clone(),
                    depth_stencil: depth_stencil.clone(),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: fragment_module,
                        entry_point: Some(fragment_entry),
                        compilation_options: Default::default(),
                        targets: &color_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        }))
        .ok()
    };

    // A pipeline without its own depth state still has to be usable in Minecraft's
    // main pass, which has a Depth32Float attachment. Build a no-op depth variant.
    let depth_compatible = depth_state.clone().unwrap_or(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: Default::default(),
        bias: Default::default(),
    });
    let with_depth = make(Some(depth_compatible), "depth");
    let without_depth = make(None, "no-depth");
    if with_depth.is_none() && without_depth.is_none() {
        log::error!("failed to create any render pipeline for {name}");
        return std::ptr::null_mut();
    }
    if with_depth.is_none() || without_depth.is_none() {
        log::warn!(
            "{name}: only the {} variant compiled",
            if with_depth.is_some() { "depth" } else { "no-depth" }
        );
    }

    Box::into_raw(Box::new(RpPipeline {
        name,
        with_depth,
        without_depth,
        bind_group_layouts,
        bindings,
        push_size,
    })) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_drop_pipeline(pipeline: *mut c_void) {
    if !pipeline.is_null() {
        drop(unsafe { Box::from_raw(pipeline as *mut RpPipeline) });
    }
}

/// Debug counters for diagnosing "nothing renders" issues.
pub static DRAW_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RENDER_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DRAWN_VERTICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_create_render_pass(
    encoder: &mut wgpu::CommandEncoder,
    spec: *const u8,
    spec_len: usize,
) -> *mut c_void {
    let spec = unsafe { std::slice::from_raw_parts(spec, spec_len) };
    let mut c = Cursor::new(spec);
    assert_eq!(c.read_u32::<LittleEndian>().unwrap(), PASS_MAGIC);
    let _version = c.read_u16::<LittleEndian>().unwrap();

    let color_count = c.read_u32::<LittleEndian>().unwrap();
    let mut color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> =
        Vec::with_capacity(color_count as usize);
    for _ in 0..color_count {
        let view = c.read_u64::<LittleEndian>().unwrap() as usize as *const wgpu::TextureView;
        let has_clear = read_bool(&mut c);
        let (r, g, b, a) = if has_clear {
            (
                c.read_f32::<LittleEndian>().unwrap(),
                c.read_f32::<LittleEndian>().unwrap(),
                c.read_f32::<LittleEndian>().unwrap(),
                c.read_f32::<LittleEndian>().unwrap(),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        if view.is_null() {
            color_attachments.push(None);
            continue;
        }
        let view = unsafe { &*view };
        color_attachments.push(Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if has_clear {
                    wgpu::LoadOp::Clear(wgpu::Color {
                        r: r as f64,
                        g: g as f64,
                        b: b as f64,
                        a: a as f64,
                    })
                } else {
                    wgpu::LoadOp::Load
                },
                store: wgpu::StoreOp::Store,
            },
        }));
    }

    let has_depth = read_bool(&mut c);
    let mut has_depth_attachment = false;
    let depth_attachment = if has_depth {
        let view = c.read_u64::<LittleEndian>().unwrap() as usize as *const wgpu::TextureView;
        let has_clear = read_bool(&mut c);
        let clear = if has_clear {
            c.read_f64::<LittleEndian>().unwrap()
        } else {
            0.0
        };
        if view.is_null() {
            None
        } else {
            has_depth_attachment = true;
            Some(wgpu::RenderPassDepthStencilAttachment {
                view: unsafe { &*view },
                depth_ops: Some(wgpu::Operations {
                    load: if has_clear {
                        wgpu::LoadOp::Clear(clear as f32)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            })
        }
    } else {
        None
    };

    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &color_attachments,
        depth_stencil_attachment: depth_attachment,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });

    RENDER_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    Box::into_raw(Box::new(RpRenderPass {
        pass: pass.forget_lifetime(),
        has_depth: has_depth_attachment,
        pipeline: None,
        uniforms: Vec::new(),
        bind_groups: Vec::new(),
        dirty: true,
        index_format: wgpu::IndexFormat::Uint32,
        viewport: None,
        scissor: None,
    })) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_drop_render_pass(pass: *mut c_void) {
    if !pass.is_null() {
        drop(unsafe { Box::from_raw(pass as *mut RpRenderPass) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_bind_pipeline(pass: *mut c_void, pipeline: *mut c_void) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if pipeline.is_null() {
        // The host could not compile this pipeline; draws against it become no-ops.
        pass.pipeline = None;
        pass.uniforms.clear();
        pass.bind_groups.clear();
        pass.dirty = false;
        return;
    }
    let pipeline = unsafe { &*(pipeline as *const RpPipeline) };
    // The host owns the pipeline pointer and guarantees it outlives the pass.
    pass.pipeline = Some(pipeline as *const RpPipeline);
    let selected = if pass.has_depth {
        pipeline
            .with_depth
            .as_ref()
            .or(pipeline.without_depth.as_ref())
    } else {
        pipeline
            .without_depth
            .as_ref()
            .or(pipeline.with_depth.as_ref())
    };
    if let Some(selected) = selected {
        pass.pass.set_pipeline(selected);
    }
    pass.uniforms = vec![None; pipeline.bindings.len()];
    pass.bind_groups = vec![None; pipeline.bind_group_layouts.len()];
    pass.dirty = true;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_uniform_buffer(
    pass: *mut c_void,
    index: u32,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if let Some(slot) = pass.uniforms.get_mut(index as usize) {
        *slot = Some(UniformValue::Buffer {
            buffer: buffer.clone(),
            offset,
            size,
        });
        pass.dirty = true;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_uniform_texture(
    pass: *mut c_void,
    index: u32,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if let Some(slot) = pass.uniforms.get_mut(index as usize) {
        *slot = Some(UniformValue::Texture {
            view: view.clone(),
            sampler: sampler.clone(),
        });
        pass.dirty = true;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_push_constants(pass: *mut c_void, data: *const u8, len: usize) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    let data = unsafe { std::slice::from_raw_parts(data, len) };
    pass.pass.set_immediates(0, data);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_viewport(pass: *mut c_void, x: f32, y: f32, w: f32, h: f32) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    pass.viewport = Some([x, y, w, h]);
    pass.pass.set_viewport(x, y, w, h, 0.0, 1.0);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_scissor(
    pass: *mut c_void,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    pass.scissor = Some([x, y, width, height]);
    pass.pass.set_scissor_rect(x, y, width, height);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_vertex_buffer(
    pass: *mut c_void,
    slot: u32,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: u64,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    pass.pass
        .set_vertex_buffer(slot, buffer.slice(offset..offset + size));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_set_index_buffer(
    pass: *mut c_void,
    buffer: &wgpu::Buffer,
    format: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    pass.index_format = if format == 0 {
        wgpu::IndexFormat::Uint16
    } else {
        wgpu::IndexFormat::Uint32
    };
    pass.pass
        .set_index_buffer(buffer.slice(..), pass.index_format);
}

fn default_uniform(wm: &WmRenderer, binding: &BindingKind) -> UniformValue {
    match binding {
        BindingKind::Buffer { .. } => UniformValue::Buffer {
            buffer: wm.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unset uniform fallback"),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            offset: 0,
            size: 256,
        },
        BindingKind::Texture { .. } => {
            let texture = wm.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("unset texture fallback"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            UniformValue::Texture {
                view: texture.create_view(&Default::default()),
                sampler: wm.gpu.device.create_sampler(&Default::default()),
            }
        }
    }
}


static DRAW_LOG_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reset the draw-log budget, e.g. when a GUI screen opens.
pub fn reset_draw_log_budget() {
    DRAW_LOG_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
}

fn maybe_log_draw(pass: &RpRenderPass, name: &str, vertices: u64) {
    use std::sync::atomic::Ordering;
    // `WGPU_MC_DRAW_LOG=1` logs the first draws; any other value is treated as
    // a case-insensitive pipeline-name filter (e.g. `WGPU_MC_DRAW_LOG=item`).
    let Ok(filter) = std::env::var("WGPU_MC_DRAW_LOG") else {
        return;
    };
    // `item_gui` logs only GUI item draws (item pipelines with a scissor set);
    // world item entities are drawn without a scissor.
    if filter == "item_gui" {
        if !name.to_ascii_lowercase().contains("item") || pass.scissor.is_none() {
            return;
        }
    } else if !filter.is_empty()
        && filter != "1"
        && !name.to_ascii_lowercase().contains(&filter.to_ascii_lowercase())
    {
        return;
    }
    let index = DRAW_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
    // `=1` logs the first draws in order (to inspect draw ordering); a name
    // filter samples every 20th matching draw (to inspect steady state).
    let sampled = filter != "1" && filter != "item_gui";
    if sampled {
        if index % 20 != 0 {
            return;
        }
    } else if index >= 400 {
        return;
    }
    {
        // Unset uniform slots fall back to a transparent 1x1 texture / zeroed
        // buffer at bind time, which renders nothing; surface them here.
        let unset: Vec<u32> = pass
            .uniforms
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_none())
            .map(|(slot, _)| slot as u32)
            .collect();
        log::info!(
            "draw #{index} gui={} pipeline={name} verts={vertices} depth={} viewport={:?} scissor={:?} uniforms={} unset={unset:?}",
            crate::IN_SCREEN.load(Ordering::Relaxed),
            pass.has_depth,
            pass.viewport,
            pass.scissor,
            pass.uniforms.len(),
        );
    }
}

fn ensure_bind_group(wm: &WmRenderer, pass: &mut RpRenderPass) {
    if !pass.dirty {
        return;
    }
    let Some(pipeline_ptr) = pass.pipeline else {
        return;
    };
    let pipeline = unsafe { &*pipeline_ptr };

    for (index, maybe_binding) in pipeline.bindings.iter().enumerate() {
        let Some((_, binding)) = maybe_binding else {
            continue;
        };
        if pass
            .uniforms
            .get(index)
            .map_or(true, |value| value.is_none())
        {
            log::warn!("uniform {index} was not set for {}", pipeline.name);
            pass.uniforms[index] = Some(default_uniform(wm, binding));
        }
        if let Some(Some(value)) = pass.uniforms.get(index)
            && !matches!(
                (binding, value),
                (BindingKind::Buffer { .. }, UniformValue::Buffer { .. })
                    | (BindingKind::Texture { .. }, UniformValue::Texture { .. })
            )
        {
            log::warn!("uniform {index} type mismatch for {}", pipeline.name);
            pass.uniforms[index] = Some(default_uniform(wm, binding));
        }
    }

    let values = pass.uniforms.clone();
    let mut entries: Vec<Vec<wgpu::BindGroupEntry>> = (0..pipeline.bind_group_layouts.len())
        .map(|_| Vec::new())
        .collect();
    for (index, maybe_binding) in pipeline.bindings.iter().enumerate() {
        let Some((set, binding)) = maybe_binding else {
            continue;
        };
        let value = values[index].as_ref().unwrap();
        match (binding, value) {
            (
                BindingKind::Buffer { binding },
                UniformValue::Buffer {
                    buffer,
                    offset,
                    size,
                },
            ) => {
                // Renderpearl hands us the *data* length (e.g. 28 bytes for a
                // vec3) while the shader's uniform struct is padded (32). Bind
                // a 16-byte-rounded size, or the rest of the buffer if that
                // would overrun; a truncated binding is a fatal wgpu error.
                let available = buffer.size().saturating_sub(*offset);
                let padded = size.next_multiple_of(16);
                let binding_size = if *size != 0 && padded <= available {
                    wgpu::BufferSize::new(padded)
                } else {
                    None
                };
                entries[*set as usize].push(wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: *offset,
                        size: binding_size,
                    }),
                })
            }
            (
                BindingKind::Texture { texture, sampler },
                UniformValue::Texture { view, sampler: s },
            ) => {
                entries[*set as usize].push(wgpu::BindGroupEntry {
                    binding: *texture,
                    resource: wgpu::BindingResource::TextureView(view),
                });
                entries[*set as usize].push(wgpu::BindGroupEntry {
                    binding: *sampler,
                    resource: wgpu::BindingResource::Sampler(s),
                });
            }
            _ => log::warn!("uniform {index} type mismatch for {}", pipeline.name),
        }
    }
    for (set, (layout, set_entries)) in pipeline
        .bind_group_layouts
        .iter()
        .zip(entries.iter())
        .enumerate()
    {
        let bind_group = wm.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&pipeline.name),
            layout,
            entries: set_entries,
        });
        pass.pass.set_bind_group(set as u32, &bind_group, &[]);
        pass.bind_groups[set] = Some(bind_group);
    }
    pass.dirty = false;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_draw(
    wm: &WmRenderer,
    pass: *mut c_void,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if pass.pipeline.is_none() {
        return;
    }
    let name = unsafe { &*(*pass.pipeline.as_ref().unwrap()) }.name.clone();
    maybe_log_draw(pass, &name, (vertex_count as u64) * (instance_count as u64));
    ensure_bind_group(wm, pass);
    DRAW_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWN_VERTICES.fetch_add((vertex_count as u64) * (instance_count as u64), std::sync::atomic::Ordering::Relaxed);
    pass.pass.draw(
        first_vertex..first_vertex + vertex_count,
        first_instance..first_instance + instance_count,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_draw_indexed(
    wm: &WmRenderer,
    pass: *mut c_void,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if pass.pipeline.is_none() {
        return;
    }
    let name = unsafe { &*(*pass.pipeline.as_ref().unwrap()) }.name.clone();
    maybe_log_draw(pass, &name, (index_count as u64) * (instance_count as u64));
    ensure_bind_group(wm, pass);
    DRAW_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWN_VERTICES.fetch_add((index_count as u64) * (instance_count as u64), std::sync::atomic::Ordering::Relaxed);
    pass.pass.draw_indexed(
        first_index..first_index + index_count,
        vertex_offset,
        first_instance..first_instance + instance_count,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_draw_indexed_indirect(
    wm: &WmRenderer,
    pass: *mut c_void,
    buffer: &wgpu::Buffer,
    offset: u64,
    draw_count: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if pass.pipeline.is_none() {
        return;
    }
    ensure_bind_group(wm, pass);
    if std::env::var_os("WGPU_MC_INDIRECT_LOG").is_some() && draw_count > 0 {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n % 20 == 0 {
            let name = unsafe { &*(pass.pipeline.unwrap()) }.name.clone();
            if name.to_ascii_lowercase().contains("item") {
                let unset = pass.uniforms.iter().filter(|u| u.is_none()).count();
                log::info!(
                    "indirect draw #{n} pipeline={name} count={draw_count} uniforms={} unset={unset}",
                    pass.uniforms.len()
                );
            }
        }
    }
    if draw_count == 1 {
        pass.pass.draw_indexed_indirect(buffer, offset);
    } else {
        for i in 0..draw_count {
            pass.pass
                .draw_indexed_indirect(buffer, offset + (i as u64) * 20);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rp_draw_indirect(
    wm: &WmRenderer,
    pass: *mut c_void,
    buffer: &wgpu::Buffer,
    offset: u64,
    draw_count: u32,
) {
    let pass = unsafe { &mut *(pass as *mut RpRenderPass) };
    if pass.pipeline.is_none() {
        return;
    }
    ensure_bind_group(wm, pass);
    if draw_count == 1 {
        pass.pass.draw_indirect(buffer, offset);
    } else {
        for i in 0..draw_count {
            pass.pass.draw_indirect(buffer, offset + (i as u64) * 16);
        }
    }
}

pub fn texture_format(ordinal: u32) -> wgpu::TextureFormat {
    RpFormat(ordinal).texture()
}
