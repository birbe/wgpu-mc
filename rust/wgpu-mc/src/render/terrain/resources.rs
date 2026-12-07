use crate::Gpu;
use crate::render::texture_array::AnimationBuffers;
use crate::util::BindableBuffer;

/// Bind group layout matching `TaskInput` in section_common.slang (field
/// order): the structured buffers get their own bindings, the scalar fields
/// land in a small default constant buffer, `prevSectionsCount` is its own
/// uniform. Shared by `MeshShaderRenderer` and the graph's mesh-pipeline path.
pub fn task_shader_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("task shader input"),
        entries: &[
            // 0: previousVisibility
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 1: currentVisibility (atomic writes from the occlusion task shader)
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 2: rejected
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 3: rejectedIndex (atomic counter)
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 4: sections
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 5: sectionQuads (the shared section buffer)
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 6: default constant buffer (cameraSection, viewProjection,
            // hizSize, hizMipCount)
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 7: hizChain (sampled 2D array)
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 8: animation entries (indexed by base sprite layer)
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 9: flattened animation tick timeline
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// Assembles the task shader bind group from its resources. Kept free-standing
/// so `new` can build it before the renderer struct exists.
#[allow(clippy::too_many_arguments)]
pub fn build_task_bind_group(
    gpu: &Gpu,
    layout: &wgpu::BindGroupLayout,
    hiz_sampled_view: &wgpu::TextureView,
    previous_visibility: &wgpu::Buffer,
    current_visibility: &wgpu::Buffer,
    rejected: &wgpu::Buffer,
    rejected_count: &wgpu::Buffer,
    section_table: &wgpu::Buffer,
    chunk_buffer: &BindableBuffer,
    frame_params: &wgpu::Buffer,
    animations: &AnimationBuffers,
) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("task shader input"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: previous_visibility.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: current_visibility.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rejected.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: rejected_count.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: section_table.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: chunk_buffer.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: frame_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(hiz_sampled_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: animations.entries.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: animations.ticks.as_entire_binding(),
            },
        ],
    })
}