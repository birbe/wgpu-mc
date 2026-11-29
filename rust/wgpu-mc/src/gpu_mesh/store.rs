//! GPU-resident section storage plus a small, explicit CPU mirror.
//!
//! The CPU does not keep a second copy of the block/light arrays. It keeps only
//! the metadata needed to maintain the section grid: origin, revision, layer
//! mask, and the resolved 3x3x3 neighbour slots. Block and light data are uploaded
//! once per revision into a fixed-size slot.

use std::collections::HashMap;
use std::mem::size_of;

use anyhow::{Result, anyhow, bail};
use bytemuck::Zeroable;
use glam::{IVec3, ivec3};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, Queue};

use super::layout::{SECTION_BLOCKS, SLOT_WORDS, SectionMeta};

pub const SLOT_BYTES: u64 = SLOT_WORDS as u64 * 4;
pub const META_BYTES: u64 = size_of::<SectionMeta>() as u64;
pub const ORIGIN_BYTES: u64 = 16;

/// A borrowed view of one decoded 16x16x16 section.
///
/// `light` is one byte per block, with the sky nibble in bits 4..7 and the block
/// nibble in bits 0..3 (the existing `LightLevel` packing).
#[derive(Clone, Copy, Debug)]
pub struct SectionSnapshot<'a> {
    pub origin: IVec3,
    pub blocks: &'a [u32],
    pub light: &'a [u8],
    /// Bits 0/1/2 mean solid/cutout/transparent blocks exist in this section.
    pub layer_mask: u32,
}

impl<'a> SectionSnapshot<'a> {
    pub fn new(origin: IVec3, blocks: &'a [u32], light: &'a [u8], layer_mask: u32) -> Self {
        Self {
            origin,
            blocks,
            light,
            layer_mask,
        }
    }
}

/// CPU-side metadata for one live slot.
#[derive(Clone, Debug)]
pub struct CpuSection {
    pub origin: IVec3,
    pub revision: u32,
    pub layer_mask: u32,
    /// Slot indices in `(dy * 9 + dz * 3 + dx)` order; -1 means absent.
    pub neighbor_slots: [i32; 27],
}

/// Fixed-size section slots in one storage buffer, one meta table, and one
/// slot-to-origin table for the render shader.
pub struct GpuSectionStore {
    capacity: u32,
    sections: Buffer,
    metas: Buffer,
    origins: Buffer,
    cpu: Vec<Option<CpuSection>>,
    free: Vec<u32>,
    by_origin: HashMap<IVec3, u32>,
    revision: u32,
    staging: Vec<u32>,
}

impl GpuSectionStore {
    pub fn new(device: &Device, capacity: u32) -> Result<Self> {
        if capacity == 0 {
            bail!("section store capacity must be greater than zero");
        }

        let section_bytes = capacity as u64 * SLOT_BYTES;
        let meta_bytes = capacity as u64 * META_BYTES;
        let origin_bytes = capacity as u64 * ORIGIN_BYTES;
        let limits = device.limits();
        let max_storage = limits.max_storage_buffer_binding_size;

        for (name, bytes) in [
            ("section slots", section_bytes),
            ("section metadata", meta_bytes),
            ("section origins", origin_bytes),
        ] {
            if bytes > max_storage {
                bail!(
                    "{name} need {bytes} bytes, but the device's max storage binding is {max_storage}"
                );
            }
            if bytes > limits.max_buffer_size {
                bail!(
                    "{name} need {bytes} bytes, but the device's max buffer size is {}",
                    limits.max_buffer_size
                );
            }
        }

        let sections = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh section slots"),
            size: section_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let metas = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh section metadata"),
            size: meta_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let origins = device.create_buffer(&BufferDescriptor {
            label: Some("gpu_mesh section origins"),
            size: origin_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            capacity,
            sections,
            metas,
            origins,
            cpu: (0..capacity).map(|_| None).collect(),
            // Reverse so pop() hands out slot 0 first, which makes logs readable.
            free: (0..capacity).rev().collect(),
            by_origin: HashMap::new(),
            revision: 0,
            staging: Vec::with_capacity(SLOT_WORDS),
        })
    }

    /// Insert or replace a section. Replacing an existing origin keeps its slot.
    ///
    /// The caller is responsible for calling this from the frame/upload thread;
    /// the CPU mirror is intentionally not synchronized.
    pub fn insert(&mut self, queue: &Queue, snapshot: &SectionSnapshot<'_>) -> Result<u32> {
        if snapshot.blocks.len() != SECTION_BLOCKS {
            bail!(
                "section at {} has {} block ids, expected {SECTION_BLOCKS}",
                snapshot.origin,
                snapshot.blocks.len()
            );
        }
        if snapshot.light.len() != SECTION_BLOCKS {
            bail!(
                "section at {} has {} light bytes, expected {SECTION_BLOCKS}",
                snapshot.origin,
                snapshot.light.len()
            );
        }

        let origin = snapshot.origin;
        let slot = match self.by_origin.get(&origin).copied() {
            Some(slot) => slot,
            None => {
                let slot = self
                    .free
                    .pop()
                    .ok_or_else(|| anyhow!("section store is full ({} slots)", self.capacity))?;
                self.by_origin.insert(origin, slot);
                slot
            }
        };

        self.revision = self.revision.wrapping_add(1);
        self.cpu[slot as usize] = Some(CpuSection {
            origin,
            revision: self.revision,
            layer_mask: snapshot.layer_mask,
            neighbor_slots: [-1; 27],
        });

        self.upload_slot(queue, slot, snapshot);
        self.write_origin(queue, slot, origin);
        self.refresh_neighbours_for(queue, origin);

        Ok(slot)
    }

    pub fn remove(&mut self, queue: &Queue, origin: IVec3) -> bool {
        let Some(slot) = self.by_origin.remove(&origin) else {
            return false;
        };
        self.cpu[slot as usize] = None;
        self.free.push(slot);

        // Make the slot visibly dead even if a draw reads a stale active-list entry.
        queue.write_buffer(
            &self.metas,
            slot as u64 * META_BYTES,
            bytemuck::bytes_of(&SectionMeta::zeroed()),
        );
        self.refresh_neighbours_for(queue, origin);
        true
    }

    /// Recompute every live section's neighbour grid. Useful after bulk inserts
    /// when the caller does not want incremental updates in the hot path.
    pub fn refresh_all_neighbours(&mut self, queue: &Queue) {
        let slots: Vec<u32> = self
            .cpu
            .iter()
            .enumerate()
            .filter_map(|(slot, section)| section.as_ref().map(|_| slot as u32))
            .collect();
        for slot in slots {
            let origin = match self.cpu[slot as usize].as_ref() {
                Some(section) => section.origin,
                None => continue,
            };
            let grid = self.compute_grid(origin);
            if let Some(section) = self.cpu[slot as usize].as_mut() {
                section.neighbor_slots = grid;
            }
            self.write_meta(queue, slot);
        }
    }

    fn refresh_neighbours_for(&mut self, queue: &Queue, origin: IVec3) {
        // Changing one section can change the grid of every section in its
        // 3x3x3 neighbourhood, including itself.
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let neighbour_origin = origin + ivec3(dx, dy, dz);
                    let Some(&slot) = self.by_origin.get(&neighbour_origin) else {
                        continue;
                    };
                    let grid = self.compute_grid(neighbour_origin);
                    if let Some(section) = self.cpu[slot as usize].as_mut() {
                        section.neighbor_slots = grid;
                    }
                    self.write_meta(queue, slot);
                }
            }
        }
    }

    fn compute_grid(&self, origin: IVec3) -> [i32; 27] {
        let mut grid = [-1; 27];
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let index = ((dy + 1) * 9 + (dz + 1) * 3 + (dx + 1)) as usize;
                    if let Some(&slot) = self.by_origin.get(&(origin + ivec3(dx, dy, dz))) {
                        grid[index] = slot as i32;
                    }
                }
            }
        }
        grid
    }

    fn upload_slot(&mut self, queue: &Queue, slot: u32, snapshot: &SectionSnapshot<'_>) {
        self.staging.clear();
        self.staging.extend_from_slice(snapshot.blocks);
        for chunk in snapshot.light.as_chunks::<4>().0 {
            self.staging.push(
                chunk[0] as u32
                    | (chunk[1] as u32) << 8
                    | (chunk[2] as u32) << 16
                    | (chunk[3] as u32) << 24,
            );
        }
        debug_assert_eq!(self.staging.len(), SLOT_WORDS);
        queue.write_buffer(
            &self.sections,
            slot as u64 * SLOT_BYTES,
            bytemuck::cast_slice(&self.staging),
        );
    }

    fn write_origin(&self, queue: &Queue, slot: u32, origin: IVec3) {
        let data = [origin.x, origin.y, origin.z, 0];
        queue.write_buffer(
            &self.origins,
            slot as u64 * ORIGIN_BYTES,
            bytemuck::cast_slice(&data),
        );
    }

    fn write_meta(&self, queue: &Queue, slot: u32) {
        let Some(section) = self.cpu[slot as usize].as_ref() else {
            return;
        };
        let meta = SectionMeta {
            origin: [section.origin.x, section.origin.y, section.origin.z, 0],
            revision: section.revision,
            slot,
            flags: SectionMeta::FLAG_ALIVE,
            layer_mask: section.layer_mask,
            neighbor_slots: section.neighbor_slots,
            _padding: 0,
        };
        queue.write_buffer(
            &self.metas,
            slot as u64 * META_BYTES,
            bytemuck::bytes_of(&meta),
        );
    }

    pub fn sections_buffer(&self) -> &Buffer {
        &self.sections
    }

    pub fn meta_buffer(&self) -> &Buffer {
        &self.metas
    }

    pub fn origins_buffer(&self) -> &Buffer {
        &self.origins
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn live_count(&self) -> usize {
        self.by_origin.len()
    }

    pub fn slot_of(&self, origin: IVec3) -> Option<u32> {
        self.by_origin.get(&origin).copied()
    }

    pub fn section(&self, slot: u32) -> Option<&CpuSection> {
        self.cpu.get(slot as usize).and_then(Option::as_ref)
    }

    /// Slots that should be dispatched this frame, in slot order.
    pub fn active_slots(&self) -> Vec<u32> {
        self.cpu
            .iter()
            .enumerate()
            .filter_map(|(slot, section)| section.as_ref().map(|_| slot as u32))
            .collect()
    }
}

/// Guard against accidentally passing a `SectionMeta` with a different layout to
/// the shader. This is the same assertion as the layout test, kept near the
/// buffer writes where the size matters.
const _: () = assert!(size_of::<SectionMeta>() == 144);
const _: () = assert!(SLOT_WORDS == 5120);
