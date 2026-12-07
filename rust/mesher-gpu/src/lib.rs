//! rust-gpu compute kernels for the shared section mesher.
//!
//! The kernels are split by responsibility:
//!
//! * [`engine`] — batched count and emission passes for the renderer.
//! * [`hiz`] — depth-chain construction and occlusion culling.
//! * [`radix`] — stable LSD radix sort for translucent face ordering.
//! * [`translucent`] — compaction, sort keys and index reordering.
//! * [`sinks`] / [`tints`] — the output and tint contracts shared by the
//!   traversal and the kernels.
//!
//! All passes call the exact same [`shared_mesh::mesh_block`] traversal and
//! encoding helpers as the CPU reference. Only reservation is GPU-specific:
//! renderer meshing atomically advances one `LayerCounter` per section/layer.

#![cfg_attr(target_arch = "spirv", no_std)]
// `target_arch = "spirv"` (and the `#[spirv]` macro's internal cfgs) only
// exist when rust-gpu builds this crate; plain `cargo check --workspace` on the
// host otherwise warns about the unknown cfg value.
#![allow(unexpected_cfgs)]

// The shared algorithm now lives in the renderer crate. `mesher_shared_only`
// (set by build.rs) removes the renderer-only half while compiling this module.
#[path = "../../wgpu-mc/src/mesher.rs"]
mod shared_mesh;

mod engine;
mod hiz;
mod radix;
mod sinks;
mod tints;
mod translucent;

pub use engine::{engine_count, engine_mesh};
pub use hiz::{
    hiz_copy_depth, hiz_next_mip, occlusion_cull, HizCopyParams, HizMipParams, HizParams,
};
pub use radix::{radix_sort_count, radix_sort_prefix, radix_sort_scatter};
pub use translucent::{translucent_apply_sorted, translucent_compact, translucent_face_keys};

const _: () = {
    assert!(shared_mesh::MAX_VERTICES % shared_mesh::VERTICES_PER_FACE as usize == 0);
    assert!(shared_mesh::MAX_INDICES == shared_mesh::MAX_VERTICES / 4 * 6);
};
