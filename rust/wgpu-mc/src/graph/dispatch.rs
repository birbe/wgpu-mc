//! Render-pass dispatch helpers for [`RenderGraph`].

use glam::{ivec3, IVec3};
use wgpu::IndexFormat;

use super::{aabb_visible, camera_planes, RenderGraph, WmBindGroup};
use crate::mc::Scene;
use crate::WmRenderer;

impl RenderGraph {
    /// Draw a debug quad pipeline (e.g. a depth/Hi-Z blit) into a pass. The
    /// pipeline is looked up by name; its bind groups must be fully declared
    /// in the graph yaml. `vertex_buffer` holds `vertex_count` clip-space quad
    /// vertices matching the `@geo_quad` layout.
    pub fn render_debug_quad_into_pass(
        &self,
        pass: &mut wgpu::RenderPass,
        name: &str,
        vertex_buffer: &wgpu::Buffer,
        vertex_count: u32,
    ) {
        let Some(bound_pipeline) = self.pipelines.get(name) else {
            return;
        };
        pass.set_pipeline(&bound_pipeline.pipeline);
        for (index, bind_group) in &bound_pipeline.bind_groups {
            match bind_group {
                WmBindGroup::Custom(bind_group) => pass.set_bind_group(*index, bind_group, &[]),
                WmBindGroup::Resource(resource) => log::warn!(
                    "debug quad pipeline {name} references resource {resource}; not bound"
                ),
            }
        }
        pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        pass.draw(0..vertex_count, 0..1);
    }

    pub(super) fn render_terrain_layer(
        &self,
        _wm: &WmRenderer,
        pass: &mut wgpu::RenderPass,
        scene: &Scene,
        pipeline_name: &str,
        layer_filter: Option<usize>,
    ) {
        let Some(bound_pipeline) = self.pipelines.get(pipeline_name) else {
            return;
        };
        let Some(pipeline_config) = self.config.pipelines.pipelines.get(pipeline_name) else {
            return;
        };

        // Minecraft may leave a scissor/viewport set for the section list it
        // was about to draw. The engine owns the full terrain pass, so reset
        // both to the whole attachment before drawing any section.
        let width = scene.depth_texture.width();
        let height = scene.depth_texture.height();
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);

        pass.set_pipeline(&bound_pipeline.pipeline);

        // Mesh-shader pipelines (taskMain/meshMain from slang) don't use the
        // per-section indexed path: the task shader iterates the section table
        // itself, driven by one bind group and one draw_mesh_tasks call.
        if pipeline_config.mesh_shader.is_some() {
            if let Some(mesh_shader) = &scene.mesh_shader {
                // One task workgroup per section; the task shader
                // DispatchMeshes the section's quad groups.
                log::info!(
                    "mesh draw {pipeline_name}: {} task groups",
                    scene.section_table.count()
                );
                pass.set_bind_group(0, &mesh_shader.task_shader_bind_group, &[]);
                // Fragment bind groups are user-declared in the pipeline config
                // and must not overlap group 0 (mesh intrinsics).
                for (index, bind_group) in &bound_pipeline.bind_groups {
                    if *index == 0 {
                        continue;
                    }
                    match bind_group {
                        WmBindGroup::Custom(bind_group) => {
                            pass.set_bind_group(*index, bind_group, &[])
                        }
                        WmBindGroup::Resource(name) => match &name[..] {
                            "@bg_ssbo_chunks" => {
                                pass.set_bind_group(*index, &scene.chunk_buffer.bind_group, &[]);
                            }
                            _ => log::warn!(
                                "mesh pipeline {pipeline_name} references resource {name}; not bound"
                            ),
                        },
                    }
                }
                pass.draw_mesh_tasks(scene.section_table.count(), 1, 1);
            } else {
                log::warn!("mesh pipeline {pipeline_name} but scene.mesh_shader is None");
            }
            return;
        }

        // The translucent layer is drawn from the GPU-compacted, GPU-sorted
        // buffers as a single call, so it needs its own bind group and index
        // buffer instead of the per-section path below.
        let translucent_frame = if layer_filter == Some(2) {
            scene.translucent_frame.as_ref()
        } else {
            None
        };

        for (index, bind_group) in &bound_pipeline.bind_groups {
            match bind_group {
                WmBindGroup::Resource(name) => match &name[..] {
                    "@bg_ssbo_chunks" => {
                        pass.set_bind_group(*index, &scene.chunk_buffer.bind_group, &[]);
                    }
                    "@bg_translucent" => {
                        if let Some(frame) = translucent_frame {
                            pass.set_bind_group(*index, &frame.bind_group, &[]);
                        }
                    }
                    _ => {}
                },
                WmBindGroup::Custom(bind_group) => {
                    pass.set_bind_group(*index, bind_group, &[]);
                }
            }
        }

        if let Some(frame) = translucent_frame {
            pass.set_index_buffer(frame.indices.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..frame.index_count, 0, 0..1);
            static TRANSLUCENT_FRAME: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let frame_number = TRANSLUCENT_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if frame_number % 300 == 0 {
                log::info!(
                    "translucent draw: {} faces, {} indices (unsorted compaction order)",
                    frame.face_count,
                    frame.index_count
                );
            }
            return;
        }
        if layer_filter == Some(2) {
            // No sorted frame means there was no translucent geometry: there is
            // nothing for the single-draw translucent pipeline to draw.
            return;
        }

        pass.set_index_buffer(scene.chunk_buffer.buffer.slice(..), IndexFormat::Uint32);

        let camera_pos = scene.camera_section_pos;
        let sections = &scene.section_storage;
        let radius = sections.width() + 2;

        let mut drawn_sections = 0usize;
        let mut drawn_indices = 0u64;
        let planes = camera_planes();
        // Resolve the section-position immediate once. Building a HashMap and
        // a fresh Vec per section showed up as allocation churn at ~10k draws
        // per frame.
        let section_offset = pipeline_config
            .immediates
            .iter()
            .find_map(|(offset, resource)| {
                (resource == "@pc_section_position").then_some(*offset as u32)
            });

        let draw_sections: Vec<(&IVec3, &crate::mc::chunk::Section)> = sections.iter().collect();

        for (pos, section) in draw_sections {
            if section.layers.iter().all(Option::is_none) {
                continue;
            }
            if layer_filter
                .is_some_and(|index| section.layers.get(index).is_none_or(Option::is_none))
            {
                continue;
            }
            let rel_pos = ivec3(pos.x - camera_pos.x, pos.y, pos.z - camera_pos.y);
            if rel_pos.x.abs() > radius || rel_pos.z.abs() > radius {
                continue;
            }
            if let Some(planes) = &planes {
                let min = [
                    rel_pos.x as f32 * 16.0,
                    rel_pos.y as f32 * 16.0,
                    rel_pos.z as f32 * 16.0,
                ];
                let max = [min[0] + 16.0, min[1] + 16.0, min[2] + 16.0];
                if !aabb_visible(planes, min, max) {
                    continue;
                }
            }

            if let Some(offset) = section_offset {
                pass.set_immediates(offset, bytemuck::cast_slice(&rel_pos.to_array()));
            }
            let mut drew = false;
            for (layer_index, layer) in section.layers.iter().enumerate() {
                if layer_filter.is_some_and(|index| index != layer_index) {
                    continue;
                }
                if let Some(layer) = layer {
                    let indices = (layer.index_range.end - layer.index_range.start) as u64;
                    drawn_indices += indices;
                    pass.draw_indexed(
                        layer.index_range.clone(),
                        0,
                        layer.vertex_range.start..layer.vertex_range.start + 1,
                    );
                    drew = true;
                }
            }
            if drew {
                drawn_sections += 1;
            }
        }

        static TERRAIN_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let frame = TERRAIN_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if frame % 300 == 0 {
            log::info!(
                "engine terrain frame {frame} layer={layer_filter:?}: sections={} width={} drawn={drawn_sections} indices={drawn_indices} buffer={:.1}/{:.1} MiB cam={camera_pos:?}",
                sections.iter().count(),
                sections.width(),
                sections.allocated_words() as f64 * 4.0 / (1024.0 * 1024.0),
                sections.capacity_words() as f64 * 4.0 / (1024.0 * 1024.0),
            );
        }
    }
}
