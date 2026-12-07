//! Small host-side entry points that do not belong to the Renderpearl adapter.

use wgpu_mc::graph::ResourceBacking;

use crate::{RENDERER, RENDER_GRAPH};

/// Marks whether a GUI screen is open so draw logging can be scoped to the
/// GUI pass (and its budget reset), without the native side polling Minecraft.
#[unsafe(no_mangle)]
pub extern "C" fn set_in_screen(in_screen: bool) {
    crate::IN_SCREEN.store(in_screen, std::sync::atomic::Ordering::Relaxed);
    if in_screen {
        crate::rp::reset_draw_log_budget();
    }
}

/// Copy one of the engine matrices out of the host's primitive array.
///
/// `matrix` points at `len` floats; the first 16 are used. Passing the array
/// as a raw pointer keeps this on the Panama path instead of JNI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn set_matrix(id: i32, matrix: *const f32, len: usize) {
    if matrix.is_null() || len < 16 {
        return;
    }
    let mut values = [0.0f32; 16];
    values.copy_from_slice(unsafe { std::slice::from_raw_parts(matrix, 16) });

    // Keep a CPU copy for the terrain frustum even if the graph is not ready.
    wgpu_mc::graph::set_camera_matrix(id as u32, values);

    let (Some(graph), Some(wm)) = (RENDER_GRAPH.get(), RENDERER.get()) else {
        return;
    };
    let name = match id {
        0 => "@mat4_perspective",
        2 => "@mat4_view",
        3 => "@mat4_model",
        _ => return,
    };
    let graph = graph.lock();
    if let Some(ResourceBacking::Buffer(buffer, _)) = graph.resources.get(name) {
        wm.gpu
            .queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(&values));
    }
}
