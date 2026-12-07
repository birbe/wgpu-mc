//! Tint sources for the renderer's batched mesh jobs.
//!
//! Block models use the job's sparse per-block tint table; fluid models use the
//! per-cell water tint stored in the halo.

use crate::shared_mesh;

/// Per-section window into the batched tint table.
pub(super) struct JobTints<'a> {
    pub(super) colors: &'a [u32],
    pub(super) base: usize,
}

impl shared_mesh::TintSource for JobTints<'_> {
    fn color(&self, block: usize, tint: usize, _default: u32) -> u32 {
        self.colors[self.base + block * 7 + tint]
    }
}

/// Per-cell fluid colour stored in the halo's fourth word.
pub(super) struct HaloFluidTint<'a> {
    pub(super) cells: &'a [u32],
    pub(super) base: usize,
}

impl shared_mesh::TintSource for HaloFluidTint<'_> {
    fn color(&self, block: usize, _tint: usize, _default: u32) -> u32 {
        // `block` is the section-local index (0..4096), while the halo is an
        // 18^3 grid with a one-cell border. Map through the halo layout; using
        // the section index directly read another cell's tint, which made
        // water/ice alternate between tinted and untinted (white) patches.
        let dim = shared_mesh::HALO_DIM as usize;
        let x = block & 15;
        let z = (block >> 4) & 15;
        let y = (block >> 8) & 15;
        let halo = ((y + 1) * dim + z + 1) * dim + x + 1;
        self.cells[self.base + halo * 4 + 3] & 0x00ff_ffff
    }
}
