#![feature(debug_closure_helpers)]
#![feature(ptr_metadata)]
extern crate core;
pub extern crate wgpu_mc;

use core::slice;
use jni::objects::{AutoElements, JByteArray, JClass, JValue, JValueOwned, ReleaseMode, WeakRef};
use jni::sys::jbyte;
use jni::{JNIEnv, JavaVM};
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use wgpu_mc::graph::RenderGraph;
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::wgpu;

mod application;
pub mod device;
mod host;
mod preprocessing;
mod registry;
mod rp;
mod section_feed;
mod shader_shim;

static RENDERER: OnceCell<wgpu_mc::WmRenderer> = OnceCell::new();
static BLITTER: OnceCell<(wgpu::RenderPipeline, wgpu::Sampler)> = OnceCell::new();
static CLEAR_COLOR_PIPELINE: OnceCell<wgpu::RenderPipeline> = OnceCell::new();
static CLEAR_REGION_PIPELINE: OnceCell<wgpu::RenderPipeline> = OnceCell::new();

/// Whether a GUI screen is open (scopes native draw logging only).
pub static IN_SCREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub static RENDER_GRAPH: OnceCell<Mutex<RenderGraph>> = OnceCell::new();

pub static CLASSLOADER: OnceCell<WeakRef> = OnceCell::new();

pub fn call_static_from_class_loader<'env>(
    env: &mut JNIEnv<'env>,
    class: &str,
    method: &str,
    sig: &str,
    args: &[JValue],
) -> jni::errors::Result<JValueOwned<'env>> {
    let class_loader = CLASSLOADER
        .get()
        .expect("class loader not initialised")
        .upgrade_local(&*env)?
        .expect("class loader was collected");
    let arg = env.new_string(class)?;
    // Use loadClass rather than findClass: NeoForge's transforming loader is
    // parent-first, and findClass would bypass the parent and try to define a
    // second copy of the mod class (duplicate class definition). loadClass
    // resolves the existing parent copy on both Fabric and NeoForge.
    let class_obj: JClass = env
        .call_method(
            class_loader,
            "loadClass",
            "(Ljava/lang/String;)Ljava/lang/Class;",
            &[JValue::Object(&arg)],
        )?
        .l()?
        .into();
    env.call_static_method(class_obj, method, sig, args)
}

struct MinecraftResourceManagerAdapter {
    jvm: JavaVM,
}

impl ResourceProvider for MinecraftResourceManagerAdapter {
    fn get_bytes(&self, id: &ResourcePath) -> Option<Vec<u8>> {
        let mut env = self.jvm.attach_current_thread().ok()?;

        let path = env.new_string(&id.0).ok()?;

        let result = call_static_from_class_loader(
            &mut env,
            "dev.birb.wgpu.rust.WgpuResourceProvider",
            "getResource",
            "(Ljava/lang/String;)[B",
            &[JValue::Object(&path.into())],
        )
        .ok()?;

        let object = result.l().ok()?;
        if object.is_null() {
            return None;
        }
        let bytes: JByteArray = object.into();

        let elements: AutoElements<jbyte> =
            unsafe { env.get_array_elements(&bytes, ReleaseMode::NoCopyBack) }.ok()?;

        let size = elements.len();
        Some(Vec::from(unsafe {
            slice::from_raw_parts(elements.as_ptr() as *const u8, size)
        }))
    }
}
