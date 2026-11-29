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

#[derive(Copy, Clone, Debug)]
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
    bind_group_layout: wgpu::BindGroupLayout,
    bindings: Vec<BindingKind>,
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
    bind_group: Option<wgpu::BindGroup>,
    dirty: bool,
    index_format: wgpu::IndexFormat,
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

struct ShaderSpec {
    stage: naga::ShaderStage,
    entry: String,
    data: ShaderData,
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

    let uniform_count = c.read_u32::<LittleEndian>().unwrap();
    let mut uniform_names = Vec::with_capacity(uniform_count as usize);
    let mut uniform_kinds = Vec::with_capacity(uniform_count as usize);
    let mut bgl_entries = Vec::new();
    let mut bindings = Vec::with_capacity(uniform_count as usize);
    let mut next_binding = 0u32;
    for _ in 0..uniform_count {
        uniform_names.push(read_string(&mut c));
        let kind = match c.read_u32::<LittleEndian>().unwrap() {
            0 => UniformKind::Uniform,
            1 => UniformKind::TexelBuffer,
            2 => UniformKind::Sampler,
            other => panic!("unsupported uniform kind {other}"),
        };
        let _format = c.read_u32::<LittleEndian>().unwrap();
        uniform_kinds.push(kind);
        match kind {
            UniformKind::Uniform => {
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bindings.push(BindingKind::Buffer {
                    binding: next_binding,
                });
                next_binding += 1;
            }
            UniformKind::TexelBuffer => {
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bindings.push(BindingKind::Buffer {
                    binding: next_binding,
                });
                next_binding += 1;
            }
            UniformKind::Sampler => {
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding + 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
                bindings.push(BindingKind::Texture {
                    texture: next_binding,
                    sampler: next_binding + 1,
                });
                next_binding += 2;
            }
        }
    }

    let mut uniform_map = std::collections::HashMap::new();
    for (index, name) in uniform_names.iter().enumerate() {
        match (&uniform_kinds[index], &bindings[index]) {
            (UniformKind::Sampler, BindingKind::Texture { texture, sampler }) => {
                uniform_map.insert(format!("{name}_wm_texshim"), (0, *texture));
                uniform_map.insert(format!("{name}_wm_sampler"), (0, *sampler));
            }
            (_, BindingKind::Buffer { binding }) => {
                uniform_map.insert(name.clone(), (0, *binding));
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
                            crate::shader_shim::shim_stage(&source, "", shader.stage, &uniform_map)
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
                                    stage: shader.stage,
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
                    crate::shader_shim::shim_stage(&source, &directives, shader.stage, &uniform_map)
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
                                stage: shader.stage,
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
            Some(map_blend(
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
                c.read_u32::<LittleEndian>().unwrap(),
            ))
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

    let bind_group_layout =
        wm.gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{name} bind group layout")),
                entries: &bgl_entries,
            });
    let layout = wm
        .gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{name} pipeline layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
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

    let primitive = wgpu::PrimitiveState {
        topology,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: if cull { Some(wgpu::Face::Back) } else { None },
        unclipped_depth: false,
        polygon_mode: polygon,
        conservative: false,
    };

    let make = |depth_stencil: Option<wgpu::DepthStencilState>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wm.gpu
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&name),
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
    let with_depth = make(Some(depth_compatible));
    let without_depth = make(None);
    if with_depth.is_none() && without_depth.is_none() {
        log::error!("failed to create any render pipeline for {name}");
        return std::ptr::null_mut();
    }

    Box::into_raw(Box::new(RpPipeline {
        name,
        with_depth,
        without_depth,
        bind_group_layout,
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

    Box::into_raw(Box::new(RpRenderPass {
        pass: pass.forget_lifetime(),
        has_depth: has_depth_attachment,
        pipeline: None,
        uniforms: Vec::new(),
        bind_group: None,
        dirty: true,
        index_format: wgpu::IndexFormat::Uint32,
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

fn ensure_bind_group(wm: &WmRenderer, pass: &mut RpRenderPass) {
    if !pass.dirty {
        return;
    }
    let Some(pipeline_ptr) = pass.pipeline else {
        return;
    };
    let pipeline = unsafe { &*pipeline_ptr };
    let mut entries = Vec::new();
    for (index, binding) in pipeline.bindings.iter().enumerate() {
        let value = pass
            .uniforms
            .get(index)
            .and_then(|v| v.as_ref())
            .unwrap_or_else(|| panic!("uniform {index} was not set for {}", pipeline.name));
        match (binding, value) {
            (
                BindingKind::Buffer { binding },
                UniformValue::Buffer {
                    buffer,
                    offset,
                    size,
                },
            ) => entries.push(wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: *offset,
                    size: wgpu::BufferSize::new(*size),
                }),
            }),
            (
                BindingKind::Texture { texture, sampler },
                UniformValue::Texture { view, sampler: s },
            ) => {
                entries.push(wgpu::BindGroupEntry {
                    binding: *texture,
                    resource: wgpu::BindingResource::TextureView(view),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: *sampler,
                    resource: wgpu::BindingResource::Sampler(s),
                });
            }
            _ => panic!("uniform {index} type mismatch for {}", pipeline.name),
        }
    }
    let bind_group = wm.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&pipeline.name),
        layout: &pipeline.bind_group_layout,
        entries: &entries,
    });
    pass.pass.set_bind_group(0, &bind_group, &[]);
    pass.bind_group = Some(bind_group);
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
    ensure_bind_group(wm, pass);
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
    ensure_bind_group(wm, pass);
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
    ensure_bind_group(wm, pass);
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
