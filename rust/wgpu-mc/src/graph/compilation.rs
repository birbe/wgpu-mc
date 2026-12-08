//! Pipeline compilation for [`RenderGraph`].

use std::collections::HashMap;

use super::pack_config::BindGroupDef;
use super::{BoundPipeline, RenderGraph, WmBindGroup, shader};
use crate::WmRenderer;

impl RenderGraph {
    pub(super) fn create_pipelines(
        &mut self,
        wm: &WmRenderer,
        custom_bind_groups: Option<HashMap<String, &wgpu::BindGroupLayout>>,
        geometry_vertex_layouts: Option<HashMap<String, Vec<wgpu::VertexBufferLayout>>>,
    ) {
        self.pipelines.clear();

        'pipelines: for (pipeline_name, pipeline_config) in &self.config.pipelines.pipelines {
            let mut owned_bind_group_layouts: Vec<wgpu::BindGroupLayout> = Vec::new();
            for (_slot, def) in &pipeline_config.bind_groups {
                if let BindGroupDef::Entries(entries) = def {
                    let Some(layout_entries) = entries
                        .iter()
                        .map(|(index, resource_id)| {
                            self.resources.get(resource_id).map(|resource| {
                                resource.get_bind_group_layout_entry(*index as u32)
                            })
                        })
                        .collect::<Option<Vec<wgpu::BindGroupLayoutEntry>>>()
                    else {
                        log::warn!(
                            "skipping pipeline {pipeline_name}: a bind group resource is missing"
                        );
                        continue 'pipelines;
                    };
                    owned_bind_group_layouts.push(wm.gpu.device.create_bind_group_layout(
                        &wgpu::BindGroupLayoutDescriptor {
                            label: None,
                            entries: &layout_entries,
                        },
                    ));
                }
            }

            let mut owned_layouts_iter = owned_bind_group_layouts.iter();
            let max_slot = pipeline_config
                .bind_groups
                .keys()
                .copied()
                .max()
                .unwrap_or(0) as usize;
            let mut bind_group_layouts: Vec<Option<&wgpu::BindGroupLayout>> =
                vec![None; max_slot + 1];
            for (slot, def) in &pipeline_config.bind_groups {
                let layout = match def {
                    BindGroupDef::Entries(_) => owned_layouts_iter.next().unwrap(),
                    BindGroupDef::Resource(resource) => match (&resource[..], &custom_bind_groups) {
                        ("@bg_ssbo_chunks", _) => wm.bind_group_layouts.get("ssbo").unwrap(),
                        ("@bg_translucent", _) => {
                            wm.bind_group_layouts.get("ssbo_translucent").unwrap()
                        }
                        ("@bg_entity", _) => wm.bind_group_layouts.get("entity").unwrap(),
                        (_, Some(custom)) => {
                            if let Some(entry) = custom.get(resource) {
                                entry
                            } else {
                                unimplemented!("{}", resource)
                            }
                        }
                        (_, None) => unimplemented!(),
                    },
                };
                bind_group_layouts[*slot as usize] = Some(layout);
            }

            let wm_bind_groups = pipeline_config
                .bind_groups
                .iter()
                .map(|(slot, def)| match def {
                    BindGroupDef::Entries(entries) => {
                        let entries = entries
                            .iter()
                            .flat_map(|(index, resource_id)| {
                                let resource = self.resources.get(resource_id).unwrap();
                                resource.get_bind_group_entries(*index as u32)
                            })
                            .collect::<Vec<wgpu::BindGroupEntry>>();

                        let bind_group =
                            wm.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: bind_group_layouts[*slot as usize].as_ref().unwrap(),
                                entries: &entries,
                            });

                        (*slot as u32, WmBindGroup::Custom(bind_group))
                    }
                    BindGroupDef::Resource(resource) => {
                        (*slot as u32, WmBindGroup::Resource(resource.clone()))
                    }
                })
                .collect::<Vec<(u32, WmBindGroup)>>();

            let immediate_size: u32 = pipeline_config
                .immediates
                .iter()
                .map(|(_index, name)| match &name[..] {
                    "@pc_mat4_model" => 64,
                    "@pc_section_position" => 12,
                    "@pc_total_sections" => 4,
                    "@pc_parts_per_entity" => 4,
                    "@pc_electrum_color" => 16,
                    "@pc_environment_data" => 68,
                    _ => unimplemented!(),
                })
                .sum();

            let layout = wm
                .gpu
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &bind_group_layouts,
                    immediate_size,
                });

            // Shader loading. A pipeline with `mesh_shader` set is created as
            // a mesh-shader pipeline: the mesh (and optionally task) stages
            // come from that module and no vertex buffers are bound. Ordinary
            // pipelines load a WGSL module named by `vertex_shader` /
            // `frag_shader` (falling back to the pipeline name) with `vert`
            // and `frag` entry points.
            let label = pipeline_name.to_string();

            let primitive = wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: self.front_face,
                cull_mode: if std::env::var_os("WGPU_MC_NO_CULL").is_some() {
                    None
                } else {
                    Some(wgpu::Face::Back)
                },
                unclipped_depth: false,
                polygon_mode: Default::default(),
                conservative: false,
            };

            let depth_stencil = pipeline_config.depth.as_ref().map(|_| {
                // Diagnostic: keep the depth attachment but make the
                // engine terrain ignore it, without disabling depth
                // for Minecraft's own pipelines.
                let engine_no_depth = std::env::var_os("WGPU_MC_ENGINE_NO_DEPTH").is_some();
                let sky_overlay = matches!(
                    pipeline_config.geometry.as_str(),
                    "@geo_sky_scatter" | "@geo_sky_fog" | "@geo_sun_moon"
                ) || pipeline_name.starts_with("debug_");
                let depth_write = !engine_no_depth && pipeline_config.depth_write;
                let depth_read = pipeline_config.depth_read;
                // The depth attachment is still part of the render pass, so
                // the pipeline must declare a matching format even when it
                // neither tests nor writes depth. `Always` (plus no writes)
                // gives it the "ignore depth" behaviour without an invalid
                // format-None pipeline.
                wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(depth_write),
                    // Terrain models contain coplanar overlay faces
                    // (e.g. grass_block_side_overlay). They must pass
                    // the depth test after the base face writes, so
                    // compare with or-equal. The direction comes from
                    // the target pass (reversed-Z in Minecraft).
                    depth_compare: Some(if engine_no_depth || sky_overlay || !depth_read {
                        wgpu::CompareFunction::Always
                    } else {
                        self.depth_compare
                    }),
                    stencil: wgpu::StencilState::default(),
                    bias: Default::default(),
                }
            });

            let fragment_targets: Vec<Option<wgpu::ColorTargetState>> = pipeline_config
                .output
                .iter()
                .map(|_| {
                    Some(wgpu::ColorTargetState {
                        format: self.color_format,
                        blend: Some(match &pipeline_config.blending[..] {
                            "alpha_blending" => wgpu::BlendState::ALPHA_BLENDING,
                            "premultiplied_alpha_blending" => {
                                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
                            }
                            "replace" => wgpu::BlendState::REPLACE,
                            "color_add_alpha_blending" => wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::Zero,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            },
                            _ => unimplemented!("Unknown blend state"),
                        }),
                        write_mask: Default::default(),
                    })
                })
                .collect();

            let render_pipeline = if let Some(mesh_shader_name) =
                pipeline_config.mesh_shader.as_deref()
            {
                let Some(pipeline) = shader::create_mesh_pipeline(
                    &wm.gpu.device,
                    &*wm.mc.resource_provider,
                    &label,
                    pipeline_name,
                    pipeline_config,
                    mesh_shader_name,
                    &bind_group_layouts,
                    &fragment_targets,
                    primitive,
                    depth_stencil,
                ) else {
                    continue;
                };
                pipeline
            } else {
                let Some(pipeline) = shader::create_standard_pipeline(
                    &wm.gpu.device,
                    &*wm.mc.resource_provider,
                    &label,
                    pipeline_name,
                    pipeline_config,
                    &layout,
                    &fragment_targets,
                    primitive,
                    depth_stencil,
                    geometry_vertex_layouts.as_ref(),
                ) else {
                    continue;
                };
                pipeline
            };

            self.pipelines.insert(
                pipeline_name.clone(),
                BoundPipeline {
                    pipeline: render_pipeline,
                    bind_groups: wm_bind_groups,
                    config: pipeline_config.clone(),
                    _bind_group_layouts: owned_bind_group_layouts,
                },
            );
        }
    }
}
