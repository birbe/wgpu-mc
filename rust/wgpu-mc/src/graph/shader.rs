use std::borrow::Cow;
use std::collections::HashMap;

use crate::graph::pack_config::PipelineConfig;
use crate::mc::resource::{ResourcePath, ResourceProvider};
use crate::render::pipeline::QuadVertex;

/// Load a plain WGSL pipeline shader from the resource pack.
pub fn load_pipeline_shader(
    resource_provider: &dyn ResourceProvider,
    device: &wgpu::Device,
    shader_name: &str,
) -> Option<wgpu::ShaderModule> {
    let path = ResourcePath(format!("wgpu_mc:shaders/{shader_name}.wgsl"));
    let bytes = resource_provider.get_bytes(&path)?;
    let source = std::str::from_utf8(&bytes).ok()?;
    Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(shader_name),
        source: wgpu::ShaderSource::Wgsl(Cow::from(source)),
    }))
}

/// The task/mesh shader modules for a Slang mesh pipeline.
///
/// On Metal both entry points live in one MSL module. On Vulkan they are kept
/// in separate SPIR-V modules: NVIDIA's Vulkan driver reads the task payload
/// as zero when `taskMain` and `meshMain` are entry points of the same module,
/// which silently discards every mesh workgroup. Splitting the stages makes
/// the payload arrive intact.
#[allow(dead_code)]
pub enum SlangMeshModules {
    /// One passthrough module containing both `taskMain` and `meshMain`.
    Combined(wgpu::ShaderModule),
    /// Separate task/mesh passthrough modules.
    Split {
        task: Option<wgpu::ShaderModule>,
        mesh: wgpu::ShaderModule,
    },
}

/// Development shortcut: the build script's absolute output paths. Prefer
/// these when present so the local dev client always uses the freshly
/// compiled Slang output, then fall back to packaged resources.
#[cfg(not(target_os = "macos"))]
fn dev_spirv(mesh_shader_name: &str, stage: &str) -> Option<Vec<u8>> {
    let path = match (mesh_shader_name, stage) {
        ("depth_prepass", "task") => option_env!("WGPUMC_SLANG_SPV_TASK_DEPTH_PREPASS"),
        ("depth_prepass", "mesh") => option_env!("WGPUMC_SLANG_SPV_MESH_DEPTH_PREPASS"),
        ("occlusion", "task") => option_env!("WGPUMC_SLANG_SPV_TASK_OCCLUSION"),
        ("occlusion", "mesh") => option_env!("WGPUMC_SLANG_SPV_MESH_OCCLUSION"),
        _ => None,
    }?;
    std::fs::read(path).ok()
}

#[cfg(target_os = "macos")]
fn dev_msl(mesh_shader_name: &str) -> Option<String> {
    let path = match mesh_shader_name {
        "depth_prepass" => option_env!("WGPUMC_SLANG_MSL_DEPTH_PREPASS"),
        "occlusion" => option_env!("WGPUMC_SLANG_MSL_OCCLUSION"),
        _ => None,
    }?;
    std::fs::read_to_string(path).ok()
}

/// Load the Slang task/mesh modules for a mesh pipeline.
///
/// `build.rs` compiles `shaders/<name>.slang` to MSL (Metal) or split SPIR-V
/// modules. Locally that build output is read directly (the old dev path);
/// otherwise the artifacts are loaded from `assets/wgpu_mc/shaders/` through
/// the [`ResourceProvider`], which is what the packaged jar uses.
pub fn load_slang_mesh_modules(
    device: &wgpu::Device,
    resource_provider: &dyn ResourceProvider,
    label: &str,
    mesh_shader_name: &str,
) -> Option<SlangMeshModules> {
    #[cfg(target_os = "macos")]
    {
        let msl = match dev_msl(mesh_shader_name) {
            Some(msl) => msl,
            None => {
                let path = ResourcePath(format!("wgpu_mc:shaders/{mesh_shader_name}.msl"));
                let Some(bytes) = resource_provider.get_bytes(&path) else {
                    log::error!("no slang MSL found for mesh shader {mesh_shader_name}");
                    return None;
                };
                let Ok(msl) = String::from_utf8(bytes) else {
                    log::error!("slang MSL for mesh shader {mesh_shader_name} is not UTF-8");
                    return None;
                };
                msl
            }
        };

        // SAFETY: the MSL is produced by our own build script from the slang
        // sources in shaders/ and is never user-supplied.
        Some(SlangMeshModules::Combined(unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(label),
                entry_points: Cow::Owned(vec![
                    wgpu::PassthroughShaderEntryPoint {
                        name: "taskMain".into(),
                        workgroup_size: (1, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: "meshMain".into(),
                        // section_common.MESH_THREADS_PER_WORKGROUP
                        workgroup_size: (32, 1, 1),
                    },
                ]),
                msl: Some(msl.into()),
                ..Default::default()
            })
        }))
    }

    #[cfg(not(target_os = "macos"))]
    {
        let load = |stage: &str, entry: &str, size: (u32, u32, u32)| {
            let path = ResourcePath(format!(
                "wgpu_mc:shaders/{mesh_shader_name}.{stage}.spv"
            ));
            let bytes = dev_spirv(mesh_shader_name, stage)
                .or_else(|| resource_provider.get_bytes(&path));
            let Some(bytes) = bytes else {
                log::error!(
                    "no slang SPIR-V {stage} module for mesh shader {mesh_shader_name}"
                );
                return None;
            };
            if bytes.len() % 4 != 0 || bytes.len() < 20 {
                log::error!(
                    "slang SPIR-V {stage} module for {mesh_shader_name} has an invalid length"
                );
                return None;
            }
            if u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != 0x0723_0203 {
                log::error!(
                    "slang SPIR-V {stage} module for {mesh_shader_name} has a bad magic number"
                );
                return None;
            }
            let spirv: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();

            // SAFETY: the SPIR-V is produced by our own build script from the
            // slang sources in shaders/ and is never user-supplied.
            Some(unsafe {
                device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some(label),
                    entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                        name: entry.into(),
                        workgroup_size: size,
                    }]),
                    spirv: Some(Cow::Owned(spirv)),
                    ..Default::default()
                })
            })
        };

        let task = load("task", "taskMain", (1, 1, 1));
        let mesh = load("mesh", "meshMain", (32, 1, 1));
        let Some(mesh) = mesh else {
            return None;
        };
        Some(SlangMeshModules::Split { task, mesh })
    }
}

/// Compile a WGSL fragment shader into the passthrough form used by the mesh
/// pipeline. The task/mesh stages are passthrough too, so wgpu cannot
/// cross-validate the fragment interface.
pub fn create_mesh_fragment_module(
    device: &wgpu::Device,
    resource_provider: &dyn ResourceProvider,
    label: &str,
    pipeline_name: &str,
    frag_shader: Option<&str>,
) -> Option<wgpu::ShaderModule> {
    let frag_name = frag_shader.unwrap_or("terrain_viewer");
    let path = ResourcePath(format!("wgpu_mc:shaders/{frag_name}.wgsl"));
    let Some(bytes) = resource_provider.get_bytes(&path) else {
        log::error!("failed to load fragment shader for mesh pipeline {pipeline_name}");
        return None;
    };
    let Ok(source) = std::str::from_utf8(&bytes) else {
        log::error!("fragment shader for mesh pipeline {pipeline_name} is not UTF-8");
        return None;
    };

    #[cfg(target_os = "macos")]
    {
        let Some(msl) = wgsl_fragment_to_msl(source, "frag") else {
            log::error!("failed to compile fragment shader for mesh pipeline {pipeline_name}");
            return None;
        };
        // SAFETY: the MSL is generated by naga from our own WGSL shader and is
        // never user-supplied.
        Some(unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(label),
                entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                    name: "frag".into(),
                    workgroup_size: (0, 0, 0),
                }]),
                msl: Some(msl.into()),
                ..Default::default()
            })
        })
    }

    #[cfg(not(target_os = "macos"))]
    {
        let Some(spirv) = wgsl_fragment_to_spirv(source, "frag") else {
            log::error!("failed to compile fragment shader for mesh pipeline {pipeline_name}");
            return None;
        };
        // SAFETY: the SPIR-V is generated by naga from our own WGSL shader and
        // is never user-supplied.
        Some(unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(label),
                entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                    name: "frag".into(),
                    workgroup_size: (0, 0, 0),
                }]),
                spirv: Some(Cow::Owned(spirv)),
                ..Default::default()
            })
        })
    }
}

/// Build a mesh-shader pipeline. The task/mesh stages come from Slang; the
/// fragment stage is the WGSL shader named by the pipeline config.
#[allow(clippy::too_many_arguments)]
pub fn create_mesh_pipeline(
    device: &wgpu::Device,
    resource_provider: &dyn ResourceProvider,
    label: &str,
    pipeline_name: &str,
    pipeline_config: &PipelineConfig,
    mesh_shader_name: &str,
    bind_group_layouts: &[Option<&wgpu::BindGroupLayout>],
    fragment_targets: &[Option<wgpu::ColorTargetState>],
    primitive: wgpu::PrimitiveState,
    depth_stencil: Option<wgpu::DepthStencilState>,
) -> Option<wgpu::RenderPipeline> {
    let modules = load_slang_mesh_modules(device, resource_provider, label, mesh_shader_name)?;
    let (task_module, mesh_module) = match &modules {
        SlangMeshModules::Combined(module) => (Some(module), module),
        SlangMeshModules::Split { task, mesh } => (task.as_ref(), mesh),
    };

    // Mesh pipelines reserve group 0 for the engine's @bg_mesh_intrinsics bind
    // group (TaskInput + Hi-Z). Fragment bind groups start at group 1.
    if bind_group_layouts
        .first()
        .and_then(|layout| *layout)
        .is_some()
    {
        log::error!(
            "mesh pipeline {pipeline_name}: bind group 0 is reserved for @bg_mesh_intrinsics"
        );
        return None;
    }

    // A mesh pipeline may have no colour targets (the depth prepass) but still
    // needs a fragment stage to alpha-test cutout geometry before it writes
    // depth. Load the fragment shader whenever one is configured.
    let fragment_module = if pipeline_config.frag_shader.is_none() {
        None
    } else {
        Some(create_mesh_fragment_module(
            device,
            resource_provider,
            label,
            pipeline_name,
            pipeline_config.frag_shader.as_deref(),
        )?)
    };
    let fragment = fragment_module.as_ref().map(|module| wgpu::FragmentState {
        module,
        entry_point: Some("frag"),
        compilation_options: Default::default(),
        targets: fragment_targets,
    });

    // Group 0 is the mesh intrinsics layout; the yaml bind groups follow at
    // their declared slots (starting at 1).
    let task_layout = crate::render::resources::task_shader_bind_group_layout(device);
    let mut mesh_layouts: Vec<Option<&wgpu::BindGroupLayout>> =
        Vec::with_capacity(bind_group_layouts.len() + 1);
    mesh_layouts.push(Some(&task_layout));
    mesh_layouts.extend_from_slice(&bind_group_layouts[1..]);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mesh intrinsics + fragment layout"),
        bind_group_layouts: &mesh_layouts,
        immediate_size: 0,
    });

    // Task+mesh: the task shader culls per section and DispatchMeshes the
    // section's quad groups. The payload-free mesh-only variant never runs.
    let task = task_module.map(|module| wgpu::TaskState {
        module,
        entry_point: Some("taskMain"),
        compilation_options: Default::default(),
    });

    Some(device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        task,
        mesh: wgpu::MeshState {
            module: mesh_module,
            entry_point: Some("meshMain"),
            compilation_options: Default::default(),
        },
        primitive,
        depth_stencil,
        multisample: Default::default(),
        fragment,
        multiview: None,
        cache: None,
    }))
}

/// Build an ordinary vertex/fragment pipeline from a WGSL module.
#[allow(clippy::too_many_arguments)]
pub fn create_standard_pipeline(
    device: &wgpu::Device,
    resource_provider: &dyn ResourceProvider,
    label: &str,
    pipeline_name: &str,
    pipeline_config: &PipelineConfig,
    layout: &wgpu::PipelineLayout,
    fragment_targets: &[Option<wgpu::ColorTargetState>],
    primitive: wgpu::PrimitiveState,
    depth_stencil: Option<wgpu::DepthStencilState>,
    geometry_vertex_layouts: Option<&HashMap<String, Vec<wgpu::VertexBufferLayout>>>,
) -> Option<wgpu::RenderPipeline> {
    let shader_name = pipeline_config
        .vertex_shader
        .as_deref()
        .or(pipeline_config.frag_shader.as_deref())
        .unwrap_or(pipeline_name);
    let Some(shader) = load_pipeline_shader(resource_provider, device, shader_name) else {
        log::error!("failed to load shader for pipeline {pipeline_name}");
        return None;
    };

    let vertex_buffer = match &pipeline_config.geometry[..] {
        "@geo_terrain_solid" | "@geo_terrain_cutout" | "@geo_terrain_translucent" => vec![],
        "@geo_quad" => vec![QuadVertex::desc()],
        _ => match geometry_vertex_layouts
            .and_then(|layouts| layouts.get(&pipeline_config.geometry))
        {
            None => unimplemented!(),
            Some(layout) => layout.clone(),
        },
    }
    .into_iter()
    .collect::<Vec<_>>();

    Some(
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vert"),
                compilation_options: Default::default(),
                buffers: &vertex_buffer.iter().cloned().map(Some).collect::<Vec<_>>(),
            },
            primitive,
            depth_stencil,
            multisample: Default::default(),
            fragment: (!pipeline_config.output.is_empty()).then(|| wgpu::FragmentState {
                module: &shader,
                entry_point: Some("frag"),
                compilation_options: Default::default(),
                targets: fragment_targets,
            }),
            cache: None,
            multiview_mask: None,
        }),
    )
}

/// Translate a WGSL fragment entry point to MSL for the passthrough Metal
/// pipeline. The mesh stage is passthrough MSL as well, so wgpu cannot reflect
/// either stage's interface; this deliberately skips full validation.
#[cfg(target_os = "macos")]
pub fn wgsl_fragment_to_msl(source: &str, entry: &str) -> Option<String> {
    let module = naga::front::wgsl::parse_str(source).ok()?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::empty(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()?;

    // wgpu-hal counts native resource slots per shader stage. Group 0 is the
    // task/mesh intrinsics layout (not visible to the fragment stage), so the
    // fragment's own group 1 bindings start at native slot 0.
    let mut resources = naga::back::msl::BindingMap::default();
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 0,
        },
        naga::back::msl::BindTarget {
            texture: Some(0),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 1,
        },
        naga::back::msl::BindTarget {
            sampler: Some(naga::back::msl::BindSamplerTarget::Resource(0)),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 2,
        },
        naga::back::msl::BindTarget {
            texture: Some(1),
            ..Default::default()
        },
    );
    resources.insert(
        naga::ResourceBinding {
            group: 1,
            binding: 3,
        },
        naga::back::msl::BindTarget {
            sampler: Some(naga::back::msl::BindSamplerTarget::Resource(1)),
            ..Default::default()
        },
    );
    let mut per_entry = naga::back::msl::EntryPointResourceMap::default();
    per_entry.insert(
        entry.to_string(),
        naga::back::msl::EntryPointResources {
            resources,
            ..Default::default()
        },
    );
    let options = naga::back::msl::Options {
        per_entry_point_map: per_entry,
        ..Default::default()
    };
    let pipeline_options = naga::back::msl::PipelineOptions {
        entry_point: Some((naga::ShaderStage::Fragment, entry.to_string())),
        ..Default::default()
    };
    let (msl, _) =
        naga::back::msl::write_string(&module, &info, &options, &pipeline_options).ok()?;

    // Slang emits TEXCOORD/TEXCOORD_n for the mesh varyings; naga emits
    // user(locN) for fragment inputs. Align the names so Metal links them.
    Some(
        msl.replace("user(loc0)", "user(TEXCOORD)")
            .replace("user(loc1)", "user(TEXCOORD_1)")
            .replace("user(loc2)", "user(TEXCOORD_2)")
            .replace("user(loc3)", "user(TEXCOORD_3)")
            .replace("user(loc4)", "user(TEXCOORD_4)")
            .replace("user(loc5)", "user(TEXCOORD_5)")
            .replace("user(loc6)", "user(TEXCOORD_6)")
            .replace("user(loc7)", "user(TEXCOORD_7)")
            .replace("user(loc8)", "user(TEXCOORD_8)")
            .replace("user(loc9)", "user(TEXCOORD_9)")
            .replace("user(loc10)", "user(TEXCOORD_10)")
            .replace("user(loc11)", "user(TEXCOORD_11)"),
    )
}

/// Translate a WGSL fragment entry point to SPIR-V for the passthrough Vulkan
/// pipeline. Like the MSL path, the mesh stage is passthrough, so wgpu cannot
/// cross-validate the interface; this deliberately skips full validation.
#[cfg(not(target_os = "macos"))]
fn wgsl_fragment_to_spirv(source: &str, entry: &str) -> Option<Vec<u32>> {
    let module = match naga::front::wgsl::parse_str(source) {
        Ok(module) => module,
        Err(err) => {
            log::error!("WGSL parse error: {err}");
            return None;
        }
    };
    let info = match naga::valid::Validator::new(
        naga::valid::ValidationFlags::empty(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    {
        Ok(info) => info,
        Err(err) => {
            log::error!("WGSL validation error: {err:?}");
            return None;
        }
    };

    let mut options = naga::back::spv::Options::default();
    // Keep the WGSL @group/@binding decorations: the mesh pipeline layout puts
    // the fragment's group 1 at Vulkan descriptor set 1 (group 0 is the
    // task/mesh intrinsics layout), so the numbers must not be compacted.
    options.fake_missing_bindings = true;
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: entry.to_string(),
    };
    match naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options)) {
        Ok(spirv) => Some(spirv),
        Err(err) => {
            log::error!("SPIR-V backend error: {err:?}");
            None
        }
    }
}
