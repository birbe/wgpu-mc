//! Small host-side entry points that do not belong to the Renderpearl adapter.

use jni::JNIEnv;
use jni::objects::{JClass, JFloatArray, ReleaseMode};
use jni::sys::{jboolean, jfloat, jint};
use jni_fn::jni_fn;
use wgpu_mc::render::graph::ResourceBacking;

use crate::{RENDER_GRAPH, RENDERER};

/// Marks whether a GUI screen is open so draw logging can be scoped to the
/// GUI pass (and its budget reset), without the native side polling Minecraft.
#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn setInScreen(_env: JNIEnv, _class: JClass, in_screen: jboolean) {
    let open = in_screen != 0;
    crate::IN_SCREEN.store(open, std::sync::atomic::Ordering::Relaxed);
    if open {
        crate::rp::reset_draw_log_budget();
    }
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn setMatrix(mut env: JNIEnv, _class: JClass, id: jint, float_array: JFloatArray) {
    let elements: jni::objects::AutoElements<jfloat> =
        unsafe { env.get_array_elements(&float_array, ReleaseMode::NoCopyBack) }.unwrap();
    if elements.len() < 16 {
        return;
    }

    let mut matrix = [0.0f32; 16];
    for (index, value) in matrix.iter_mut().enumerate() {
        *value = elements[index];
    }

    // Keep a CPU copy for the terrain frustum even if the graph is not ready.
    wgpu_mc::render::graph::set_camera_matrix(id as u32, matrix);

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
            .write_buffer(buffer, 0, bytemuck::cast_slice(&matrix));
    }
}
