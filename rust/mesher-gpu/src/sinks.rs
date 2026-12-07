//! Sinks that receive geometry from the shared meshing traversal.
//!
//! The CPU reference, the count pass and the renderer emission pass all run the
//! same `mesh_block_tinted` traversal; only the sink differs. Keeping the sinks
//! separate from the kernels makes that contract visible.

use crate::shared_mesh::{
    LayerCounter, MeshSink, COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX,
    INDICES_PER_FACE, RENDER_LAYER_COUNT, VERTEX_WORDS, VERTICES_PER_FACE,
};
use spirv_std::arch::atomic_i_add;

/// Single-buffer sink used by the harness kernels. Renderer meshing uses
/// [`LayerSink`], which routes each face to a per-layer counter and output
/// range.
pub(super) struct GpuSink<'a> {
    pub(super) vertices: &'a mut [u32],
    pub(super) indices: &'a mut [u32],
    pub(super) counters: &'a mut [u32],
    pub(super) vertex_word_offset: usize,
    pub(super) index_offset: usize,
    pub(super) counter_offset: usize,
    pub(super) vertex_capacity: u32,
    pub(super) index_capacity: u32,
}

impl GpuSink<'_> {
    #[inline]
    fn atomic_add(&mut self, counter: usize, value: u32) -> u32 {
        unsafe {
            atomic_i_add::<
                u32,
                { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
            >(&mut self.counters[self.counter_offset + counter], value)
        }
    }
}

impl MeshSink for GpuSink<'_> {
    fn reserve_face(&mut self, _layer: u32) -> Option<(u32, u32)> {
        let vertex_base = self.atomic_add(COUNTER_VERTEX, VERTICES_PER_FACE);
        let index_base = self.atomic_add(COUNTER_INDEX, INDICES_PER_FACE);

        if vertex_base + VERTICES_PER_FACE > self.vertex_capacity
            || index_base + INDICES_PER_FACE > self.index_capacity
        {
            self.counters[self.counter_offset + COUNTER_OVERFLOW] = 1;
            return None;
        }

        self.atomic_add(COUNTER_FACE, 1);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], _layer: u32) {
        let base = self.vertex_word_offset + index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32, _layer: u32) {
        self.indices[self.index_offset + index as usize] = value;
    }
}

/// Count pass sink: reserves faces but discards the actual geometry.
pub(super) struct CountSink {
    pub(super) faces: u32,
}

impl MeshSink for CountSink {
    fn reserve_face(&mut self, _layer: u32) -> Option<(u32, u32)> {
        self.faces += 1;
        Some((0, 0))
    }
    fn write_vertex(&mut self, _index: u32, _words: [u32; VERTEX_WORDS], _layer: u32) {}
    fn write_index(&mut self, _index: u32, _value: u32, _layer: u32) {}
}

/// Multi-layer renderer sink. Layer counters and output ranges are flat arrays;
/// the model's layer index selects which counter slot receives each face.
pub(super) struct LayerSink<'a> {
    pub(super) vertices: &'a mut [u32],
    pub(super) indices: &'a mut [u32],
    pub(super) layer_counters: &'a mut [LayerCounter],
    pub(super) job: usize,
    pub(super) vertex_word_offset: usize,
    pub(super) index_offset: usize,
    pub(super) vertex_capacity: u32,
    pub(super) index_capacity: u32,
}

impl LayerSink<'_> {
    #[inline]
    fn counter(&mut self, layer: u32) -> &mut LayerCounter {
        &mut self.layer_counters[self.job * RENDER_LAYER_COUNT + layer as usize]
    }

    #[inline]
    fn atomic_add(&mut self, layer: u32, counter: usize, value: u32) -> u32 {
        let slot = self.counter(layer);
        unsafe {
            if counter == COUNTER_VERTEX {
                atomic_i_add::<
                    u32,
                    { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.vertex, value)
            } else if counter == COUNTER_INDEX {
                atomic_i_add::<
                    u32,
                    { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.index, value)
            } else if counter == COUNTER_FACE {
                atomic_i_add::<
                    u32,
                    { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.face, value)
            } else {
                atomic_i_add::<
                    u32,
                    { crate::shared_mesh::ATOMIC_SCOPE_DEVICE },
                    { crate::shared_mesh::ATOMIC_SEMANTICS_UNIFORM },
                >(&mut slot.overflow, value)
            }
        }
    }
}

impl MeshSink for LayerSink<'_> {
    fn reserve_face(&mut self, layer: u32) -> Option<(u32, u32)> {
        let vertex_base = self.atomic_add(layer, COUNTER_VERTEX, VERTICES_PER_FACE);
        let index_base = self.atomic_add(layer, COUNTER_INDEX, INDICES_PER_FACE);

        if vertex_base + VERTICES_PER_FACE > self.vertex_capacity
            || index_base + INDICES_PER_FACE > self.index_capacity
        {
            self.counter(layer).overflow = 1;
            return None;
        }

        self.atomic_add(layer, COUNTER_FACE, 1);
        Some((vertex_base, index_base))
    }

    fn write_vertex(&mut self, index: u32, words: [u32; VERTEX_WORDS], _layer: u32) {
        let base = self.vertex_word_offset + index as usize * VERTEX_WORDS;
        let mut i = 0;
        while i < VERTEX_WORDS {
            self.vertices[base + i] = words[i];
            i += 1;
        }
    }

    fn write_index(&mut self, index: u32, value: u32, _layer: u32) {
        self.indices[self.index_offset + index as usize] = value;
    }
}
