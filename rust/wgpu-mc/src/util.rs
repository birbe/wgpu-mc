use crate::WmRenderer;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::cmp::min;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ptr::drop_in_place;
use std::sync::Arc;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BindGroupDescriptor, BindGroupEntry, BufferAddress, BufferDescriptor};

const ALIGN: usize = 8;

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

// pub struct AVec<T: Send + Sync> {
//     capacity: AtomicUsize,
//     length: AtomicUsize,
//     data: *mut T
// }
//
// impl<T: Send + Sync> AVec<T> {
//     pub fn new(capacity: usize) -> Self {
//         let layout = Layout::array::<T>(capacity)
//             .unwrap();
//         let data = unsafe {
//             std::alloc::alloc(layout) as *mut T
//         };
//
//         Self {
//             capacity: AtomicUsize::new(capacity),
//             length: AtomicUsize::new(0),
//             data
//         }
//     }
//
//     pub fn insert(&self, t: T) {
//         let index = self.length.fetch_add(1, Ordering::Acquire);
//         if index - 1 > self.capacity.fetch_add(0, Ordering::AcqRel) {
//
//         }
//     }
// }
