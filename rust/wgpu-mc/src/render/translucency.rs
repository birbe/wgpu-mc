//! GPU radix sort used to order translucent terrain sections back-to-front.
//!
//! The sort itself is implemented by the rust-gpu kernel in `mesher-gpu`
//! (`radix_sort_count` / `radix_sort_scatter`). This module owns the small
//! host-side ping-pong buffers and the histogram prefix pass.

use std::sync::mpsc;

use wgpu::util::DeviceExt;

use crate::Gpu;

const RADIX_BITS: u32 = 4;
const RADIX_BINS: usize = 1 << RADIX_BITS;
const RADIX_PASSES: u32 = 32 / RADIX_BITS;

pub struct RadixSorter {
    count_layout: wgpu::BindGroupLayout,
    scatter_layout: wgpu::BindGroupLayout,
    count_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
}

impl RadixSorter {
    pub fn new(gpu: &Gpu) -> Self {
        let source = crate::mesher::gpu::block_shader_source();
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("translucency radix sort"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });

        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let count_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("radix count layout"),
                entries: &[
                    storage(0, true),
                    storage(1, false),
                    storage(2, true),
                ],
            });
        let scatter_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("radix scatter layout"),
                entries: &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, false),
                    storage(3, false),
                    storage(4, false),
                    storage(5, true),
                ],
            });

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
            count_pipeline: pipeline(&count_layout, "radix_sort_count"),
            scatter_pipeline: pipeline(&scatter_layout, "radix_sort_scatter"),
            count_layout,
            scatter_layout,
        }
    }

    /// Sort `values` by the corresponding `keys`, ascending.
    pub fn sort(&self, gpu: &Gpu, keys: &[u32], values: &[u32]) -> Vec<u32> {
        if keys.is_empty() {
            return Vec::new();
        }
        assert_eq!(keys.len(), values.len());

        let size = (keys.len() * 4) as u64;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let initial = |label: &str, data: &[u32]| {
            gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: storage,
            })
        };

        let mut keys_a = initial("radix keys a", keys);
        let mut values_a = initial("radix values a", values);
        let mut keys_b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix keys b"),
            size: size.max(4),
            usage: storage,
            mapped_at_creation: false,
        });
        let mut values_b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix values b"),
            size: size.max(4),
            usage: storage,
            mapped_at_creation: false,
        });
        let counts = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix counts"),
            size: (RADIX_BINS * 4) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let offsets = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix offsets"),
            size: (RADIX_BINS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("radix params"),
            contents: bytemuck::cast_slice(&[keys.len() as u32, 0]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix counts readback"),
            size: (RADIX_BINS * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count_bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix count bind"),
            layout: &self.count_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: keys_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });

        let dispatch = (keys.len() as u32).div_ceil(64);
        for pass in 0..RADIX_PASSES {
            gpu.queue.write_buffer(
                &params,
                0,
                bytemuck::cast_slice(&[keys.len() as u32, pass * RADIX_BITS]),
            );
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("radix count"),
                });
            encoder.clear_buffer(&counts, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.count_pipeline);
                pass.set_bind_group(0, &count_bind, &[]);
                pass.dispatch_workgroups(dispatch, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&counts, 0, &staging, 0, (RADIX_BINS * 4) as u64);
            gpu.queue.submit(Some(encoder.finish()));

            let (sender, receiver) = mpsc::channel();
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("radix count poll failed");
            receiver
                .recv()
                .expect("radix count callback dropped")
                .expect("radix count map failed");
            let histogram = {
                let data = staging.slice(..).get_mapped_range().expect("radix map");
                data.chunks_exact(4)
                    .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            staging.unmap();

            let mut prefix = [0u32; RADIX_BINS];
            let mut running = 0u32;
            for (index, count) in histogram.iter().enumerate() {
                prefix[index] = running;
                running += *count;
            }
            gpu.queue
                .write_buffer(&offsets, 0, bytemuck::cast_slice(&prefix));

            let scatter_bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radix scatter bind"),
                layout: &self.scatter_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: keys_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: values_a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: keys_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: values_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("radix scatter"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.scatter_pipeline);
                pass.set_bind_group(0, &scatter_bind, &[]);
                pass.dispatch_workgroups(dispatch, 1, 1);
            }
            gpu.queue.submit(Some(encoder.finish()));
            std::mem::swap(&mut keys_a, &mut keys_b);
            std::mem::swap(&mut values_a, &mut values_b);
        }

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix result readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("radix result copy"),
            });
        encoder.copy_buffer_to_buffer(&values_a, 0, &readback, 0, size);
        gpu.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("radix result poll failed");
        receiver
            .recv()
            .expect("radix result callback dropped")
            .expect("radix result map failed");
        let sorted = {
            let data = readback.slice(..).get_mapped_range().expect("radix map");
            data.chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect()
        };
        readback.unmap();
        sorted
    }
}
