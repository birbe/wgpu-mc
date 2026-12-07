//! GPU-only translucent terrain ordering.
//!
//! Every visible translucent section is compacted into one contiguous vertex
//! buffer and one contiguous index buffer by [`translucent_compact`]. Each face
//! then receives a camera-distance sort key ([`translucent_face_keys`]), the
//! keys are ordered with an LSD radix sort (still on the GPU), and finally the
//! compacted index buffer is rewritten in back-to-front order
//! ([`translucent_apply_sorted`]). The renderer draws that single index buffer
//! with one call, so no host round-trip or per-section draw ordering is needed.
//!
//! The kernels live in the rust-gpu `mesher-gpu` crate and are surfaced here by
//! transpiling that crate's SPIR-V module to WGSL.

use wgpu::util::DeviceExt;

use crate::Gpu;
use crate::mesher::TranslucentCopy;
use crate::render::texture_array::AnimationBuffers;

const RADIX_BITS: u32 = 4;
const RADIX_BINS: usize = 1 << RADIX_BITS;
const RADIX_PASSES: u32 = 32 / RADIX_BITS;

// The type lives in `mesher.rs`, which is also compiled for SPIR-V where
// bytemuck is unavailable, so the host-side padding impl belongs here.
unsafe impl bytemuck::Zeroable for TranslucentCopy {}
unsafe impl bytemuck::Pod for TranslucentCopy {}

/// One prepared translucent draw. The vertex and index buffers are drawn as a
/// single `draw_indexed`; `bind_group` supplies the compacted vertices and the
/// per-vertex section positions to the terrain shader.
pub struct TranslucentFrame {
    pub vertices: wgpu::Buffer,
    /// Three words of section position per compacted vertex.
    pub section_positions: wgpu::Buffer,
    /// Compacted indices, optionally reordered back-to-front.
    pub indices: wgpu::Buffer,
    pub index_count: u32,
    pub face_count: u32,
    /// Game time for the animated water/lava frames (uniform, updated each
    /// frame without rebuilding the draw).
    pub animation_time: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

pub struct TranslucentPipeline {
    compact_pipeline: wgpu::ComputePipeline,
    compact_layout: wgpu::BindGroupLayout,
    key_pipeline: wgpu::ComputePipeline,
    key_layout: wgpu::BindGroupLayout,
    apply_pipeline: wgpu::ComputePipeline,
    apply_layout: wgpu::BindGroupLayout,
    count_pipeline: wgpu::ComputePipeline,
    count_layout: wgpu::BindGroupLayout,
    scatter_pipeline: wgpu::ComputePipeline,
    scatter_layout: wgpu::BindGroupLayout,
    prefix_pipeline: wgpu::ComputePipeline,
    prefix_layout: wgpu::BindGroupLayout,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Verify the GPU sorter end to end. Only used when
/// `WGPU_MC_VERIFY_TRANSLUCENT` is set, because it blocks on a readback.
fn verify_sorted(gpu: &Gpu, keys: &wgpu::Buffer, values: &wgpu::Buffer, face_count: u32) {
    use std::sync::mpsc;

    let bytes = (face_count * 4) as u64;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("translucent verify readback"),
        size: bytes * 2,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(keys, 0, &staging, 0, bytes);
    encoder.copy_buffer_to_buffer(values, 0, &staging, bytes, bytes);
    gpu.queue.submit(Some(encoder.finish()));

    let (sender, receiver) = mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    if receiver.recv().map(|r| r.is_err()).unwrap_or(true) {
        log::error!("translucent verify: readback failed");
        return;
    }
    let mapped = match staging.slice(..).get_mapped_range() {
        Ok(mapped) => mapped,
        Err(error) => {
            log::error!("translucent verify: map failed: {error}");
            return;
        }
    };
    let words = mapped
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    let sorted_keys = &words[..face_count as usize];
    let sorted_values = &words[face_count as usize..];
    let mut inversions = 0usize;
    let mut out_of_range = 0usize;
    for pair in sorted_keys.windows(2) {
        if pair[0] > pair[1] {
            inversions += 1;
        }
    }
    for &value in sorted_values {
        if value >= face_count {
            out_of_range += 1;
        }
    }
    if inversions == 0 && out_of_range == 0 {
        log::info!(
            "translucent verify: {face_count} faces sorted correctly (nearest key {:#x}, farthest {:#x})",
            sorted_keys.last().copied().unwrap_or(0),
            sorted_keys.first().copied().unwrap_or(0),
        );
    } else {
        log::error!(
            "translucent verify FAILED: {inversions} key inversions, {out_of_range} out-of-range face ids"
        );
    }
    drop(mapped);
    staging.unmap();
}

impl TranslucentPipeline {
    pub fn new(gpu: &Gpu) -> Self {
        let source = crate::mesher::gpu::block_shader_source();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("translucent sort"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                })
        };
        let compact_layout = layout(
            "translucent compact",
            &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
            ],
        );
        let key_layout = layout(
            "translucent keys",
            &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, true),
            ],
        );
        let apply_layout = layout(
            "translucent apply",
            &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, true),
            ],
        );
        let count_layout = layout(
            "translucent radix count",
            &[storage(0, true), storage(1, false), storage(2, true)],
        );
        let scatter_layout = layout(
            "translucent radix scatter",
            &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, true),
            ],
        );
        let prefix_layout = layout(
            "translucent radix prefix",
            &[storage(0, true), storage(1, false)],
        );
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str| {
            let pipeline_layout =
                gpu.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size: 0,
                    });
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            compact_pipeline: pipeline(&compact_layout, "translucent_compact"),
            compact_layout,
            key_pipeline: pipeline(&key_layout, "translucent_face_keys"),
            key_layout,
            apply_pipeline: pipeline(&apply_layout, "translucent_apply_sorted"),
            apply_layout,
            count_pipeline: pipeline(&count_layout, "radix_sort_count"),
            count_layout,
            scatter_pipeline: pipeline(&scatter_layout, "radix_sort_scatter"),
            scatter_layout,
            prefix_pipeline: pipeline(&prefix_layout, "radix_sort_prefix"),
            prefix_layout,
        }
    }

    /// Compact every translucent face into one vertex/index pair. Sorting is
    /// optional: while `sort` is false the geometry is drawn in compaction
    /// order, which is enough to bring water/ice up without the radix pass.
    pub fn build(
        &self,
        gpu: &Gpu,
        source: &wgpu::Buffer,
        section_layout: &wgpu::BindGroupLayout,
        records: &[TranslucentCopy],
        total_vertex_words: u32,
        total_indices: u32,
        camera: [f32; 3],
        sort: bool,
        animations: &AnimationBuffers,
        animation_time: f32,
    ) -> Option<TranslucentFrame> {
        let face_count = total_indices / 6;
        if records.is_empty() || face_count == 0 || total_indices == 0 {
            return None;
        }
        let vertex_count = total_vertex_words / 4;
        let storage = wgpu::BufferUsages::STORAGE;
        let init = |label: &str, data: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: data,
                    usage: storage | wgpu::BufferUsages::COPY_DST,
                })
        };
        let sized = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let head = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("translucent section records"),
                contents: bytemuck::cast_slice(records),
                usage: storage,
            });
        let vertices = sized(
            "translucent compact vertices",
            total_vertex_words as u64 * 4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let section_positions = sized(
            "translucent section positions",
            vertex_count as u64 * 3 * 4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let compact_indices = sized(
            "translucent compact indices",
            total_indices as u64 * 4,
            storage | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_SRC,
        );

        let bind = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries,
            })
        };
        let compact_bind = bind(
            &self.compact_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: head.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: compact_indices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: section_positions.as_entire_binding(),
                },
            ],
        );

        let dispatch = face_count.div_ceil(64);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mut encode = |encoder: &mut wgpu::CommandEncoder,
                          pipeline: &wgpu::ComputePipeline,
                          bind_group: &wgpu::BindGroup,
                          workgroups: u32| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        };

        encode(
            &mut encoder,
            &self.compact_pipeline,
            &compact_bind,
            records.len() as u32,
        );

        // The translucent path can draw the compacted index buffer as-is.
        // Sorting is kept behind `sort` so the geometry can be brought up
        // without paying for the radix pass yet.
        let indices = if sort {
            let out_indices = sized(
                "translucent sorted indices",
                total_indices as u64 * 4,
                storage | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_SRC,
            );
            let keys_a = sized(
                "translucent keys a",
                face_count as u64 * 4,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let keys_b = sized(
                "translucent keys b",
                face_count as u64 * 4,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let values_a = sized(
                "translucent values a",
                face_count as u64 * 4,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let values_b = sized(
                "translucent values b",
                face_count as u64 * 4,
                storage | wgpu::BufferUsages::COPY_SRC,
            );
            let radix_groups = face_count.div_ceil(64);
            let hist_words = radix_groups as u64 * RADIX_BINS as u64;
            let hist = sized(
                "translucent radix histograms",
                hist_words * 4,
                storage | wgpu::BufferUsages::COPY_DST,
            );
            let group_offsets = sized("translucent radix offsets", hist_words * 4, storage);
            let face_params = init(
                "translucent face params",
                bytemuck::cast_slice(&[
                    face_count,
                    camera[0].to_bits(),
                    camera[1].to_bits(),
                    camera[2].to_bits(),
                ]),
            );
            let radix_params = (0..RADIX_PASSES)
                .map(|pass| {
                    init(
                        "translucent radix params",
                        bytemuck::cast_slice(&[face_count, pass * RADIX_BITS]),
                    )
                })
                .collect::<Vec<_>>();

            let key_bind = bind(
                &self.key_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: vertices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: section_positions.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: compact_indices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: keys_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: values_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: face_params.as_entire_binding(),
                    },
                ],
            );
            let prefix_bind = bind(
                &self.prefix_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: hist.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: group_offsets.as_entire_binding(),
                    },
                ],
            );

            encode(&mut encoder, &self.key_pipeline, &key_bind, dispatch);

            let mut keys_read = &keys_a;
            let mut values_read = &values_a;
            let mut keys_write = &keys_b;
            let mut values_write = &values_b;
            for shift in 0..RADIX_PASSES {
                let params = &radix_params[shift as usize];
                let count_bind = bind(
                    &self.count_layout,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: keys_read.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: hist.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: params.as_entire_binding(),
                        },
                    ],
                );
                let scatter_bind = bind(
                    &self.scatter_layout,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: keys_read.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: values_read.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: keys_write.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: values_write.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: group_offsets.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: params.as_entire_binding(),
                        },
                    ],
                );
                encode(&mut encoder, &self.count_pipeline, &count_bind, dispatch);
                encode(&mut encoder, &self.prefix_pipeline, &prefix_bind, 1);
                encode(&mut encoder, &self.scatter_pipeline, &scatter_bind, dispatch);
                std::mem::swap(&mut keys_read, &mut keys_write);
                std::mem::swap(&mut values_read, &mut values_write);
            }

            let apply_bind = bind(
                &self.apply_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: compact_indices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: values_read.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_indices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: face_params.as_entire_binding(),
                    },
                ],
            );
            encode(&mut encoder, &self.apply_pipeline, &apply_bind, dispatch);
            gpu.queue.submit(Some(encoder.finish()));

            if std::env::var_os("WGPU_MC_VERIFY_TRANSLUCENT").is_some() {
                verify_sorted(gpu, keys_read, values_read, face_count);
            }
            out_indices
        } else {
            gpu.queue.submit(Some(encoder.finish()));
            compact_indices
        };

        let animation_time_buffer = sized(
            "translucent animation time",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let animation_time_value = [animation_time, 0.0, 0.0, 0.0];
        gpu.queue.write_buffer(
            &animation_time_buffer,
            0,
            bytemuck::cast_slice(&animation_time_value),
        );

        let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("translucent frame"),
            layout: section_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: section_positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: animations.entries.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: animations.ticks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: animation_time_buffer.as_entire_binding(),
                },
            ],
        });

        Some(TranslucentFrame {
            vertices,
            section_positions,
            indices,
            index_count: total_indices,
            face_count,
            animation_time: animation_time_buffer,
            bind_group,
        })
    }
}
