#![feature(debug_closure_helpers)]
#![feature(ptr_metadata)]
pub extern crate wgpu_mc;
extern crate core;

use core::slice;
use jni::objects::{
    AutoElements, JByteArray, JClass, JString, JValue, JValueOwned, ReleaseMode, WeakRef,
};
use jni::sys::{jbyte, jstring};
use jni::{JNIEnv, JavaVM};
use jni_fn::jni_fn;
use once_cell::sync::{Lazy, OnceCell};
use parking_lot::Mutex;
use wgpu_mc::mc::block::BlockstateKey;
use wgpu_mc::mc::resource::{ResourcePath, ResourceProvider};
use wgpu_mc::render::graph::RenderGraph;
use wgpu_mc::wgpu;

mod application;
pub mod device;
mod preprocessing;
mod registry;
mod host;
mod rp;
mod section_feed;
mod shader_shim;

static RENDERER: OnceCell<wgpu_mc::WmRenderer> = OnceCell::new();
static BLITTER: OnceCell<(wgpu::RenderPipeline, wgpu::Sampler)> = OnceCell::new();
static CLEAR_COLOR_PIPELINE: OnceCell<wgpu::RenderPipeline> = OnceCell::new();

pub static RENDER_GRAPH: OnceCell<Mutex<RenderGraph>> = OnceCell::new();

static AIR: Lazy<BlockstateKey> = Lazy::new(|| {
    let wm = RENDERER.get().expect("renderer not initialised");
    let manager = wm.mc.block_manager.load_full();
    let manager = manager.as_ref().as_ref().expect("block manager not baked");
    BlockstateKey {
        block: manager
            .blocks
            .get_full("minecraft:air")
            .expect("missing minecraft:air")
            .0 as u16,
        augment: 0,
    }
});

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
    let class_obj: JClass = env
        .call_method(
            class_loader,
            "findClass",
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

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn getBackend(env: JNIEnv, _class: JClass) -> jstring {
    let renderer = RENDERER.get().expect("renderer not initialised");
    env.new_string(renderer.get_backend_description())
        .unwrap()
        .into_raw()
}

#[jni_fn("dev.birb.wgpu.rust.WgpuNative")]
pub fn sendRunDirectory(mut env: JNIEnv, _class: JClass, dir: JString) {
    let _dir: String = env.get_string(&dir).unwrap().into();
}
