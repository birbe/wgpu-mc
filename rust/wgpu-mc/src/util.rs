use crate::WmRenderer;
use std::sync::Arc;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BindGroupDescriptor, BindGroupEntry, BufferAddress, BufferDescriptor};

#[derive(Debug)]
///There are a couple bind group layouts which are roughly the same, such as `ssbo` or `matrix` but have slightly different semantics; this
/// is a convenience struct to deduplicate code
pub struct BindableBuffer {
    pub buffer: Arc<wgpu::Buffer>,
    pub bind_group: wgpu::BindGroup,
    pub size: BufferAddress,
}

impl BindableBuffer {
    pub fn new(wm: &WmRenderer, data: &[u8], usage: wgpu::BufferUsages, layout_name: &str) -> Self {
        let layout = wm.bind_group_layouts.get(layout_name).unwrap();

        let buffer = Arc::new(wm.gpu.device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: data,
            usage,
        }));

        let bind_group = wm.gpu.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });

        Self {
            buffer,
            bind_group,
            size: data.len() as BufferAddress,
        }
    }

    ///Creates a BindableBuffer without uploading any data
    pub fn new_deferred(
        wm: &WmRenderer,
        size: BufferAddress,
        usage: wgpu::BufferUsages,
        layout_name: &str,
    ) -> Self {
        assert_eq!(size & 0b11, 0);

        let layout = wm.bind_group_layouts.get(layout_name).unwrap();

        let buffer = Arc::new(wm.gpu.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        }));

        let bind_group = wm.gpu.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });

        Self {
            buffer,
            bind_group,
            size,
        }
    }
}

