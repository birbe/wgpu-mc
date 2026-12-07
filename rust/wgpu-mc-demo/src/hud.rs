//! egui integration (egui-winit + a locally patched egui-wgpu).
//!
//! Upstream `egui-wgpu` 0.38 depends on wgpu 30, while the engine (and this
//! demo) use wgpu 31. The vendored copy under `vendor/egui-wgpu` is the
//! released 0.38 source with two mechanical wgpu-31 compatibility edits:
//! `TextureFormat::is_srgb()` -> `has_srgb_suffix()` and the new
//! `texture_binding_view_dimension` texture-descriptor field. Everything else
//! is unchanged.

use egui::{Context, FullOutput, ViewportId};
use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor};
use egui_winit::State;
use wgpu_mc::wgpu;
use winit::event::WindowEvent;
use winit::window::Window;

pub struct Hud {
    pub ctx: Context,
    state: State,
    renderer: Renderer,
    paint_jobs: Vec<egui::ClippedPrimitive>,
    screen: ScreenDescriptor,
}

impl Hud {
    pub fn new(window: &Window, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ctx = Context::default();
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = egui::Color32::from_rgba_premultiplied(10, 12, 18, 242);
        visuals.panel_fill = egui::Color32::from_rgba_premultiplied(10, 12, 18, 242);
        visuals.override_text_color = Some(egui::Color32::from_gray(235));
        ctx.set_visuals(visuals);
        let max_texture_side = device.limits().max_texture_dimension_2d as usize;
        let state = State::new(
            ctx.clone(),
            ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(max_texture_side),
        );
        let renderer = Renderer::new(device, format, RendererOptions::default());
        Self {
            ctx,
            state,
            renderer,
            paint_jobs: Vec::new(),
            screen: ScreenDescriptor {
                size_in_pixels: [1, 1],
                pixels_per_point: 1.0,
            },
        }
    }

    pub fn on_window_event(
        &mut self,
        window: &Window,
        event: &WindowEvent,
    ) -> egui_winit::EventResponse {
        self.state.on_window_event(window, event)
    }

    /// Run one egui frame, upload texture deltas and tessellate the output.
    /// Returns whatever the UI closure returns (used to collect button/slider
    /// actions without borrowing the rest of `AppState`).
    pub fn run<T>(
        &mut self,
        window: &Window,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size_in_pixels: [u32; 2],
        mut ui: impl FnMut(&Context) -> T,
    ) -> T {
        let raw_input = self.state.take_egui_input(window);
        let mut user_output = None;
        let output = self
            .ctx
            .run_pass(raw_input, |ctx| user_output = Some(ui(ctx)));
        let FullOutput {
            platform_output,
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = output;

        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(device, queue, *id, delta);
            }
        }
        for id in &textures_delta.free {
            self.renderer.free_texture(id);
        }
        textures_delta.clear();
        self.state.handle_platform_output(window, platform_output);

        self.paint_jobs = self.ctx.tessellate(shapes, pixels_per_point);
        self.screen = ScreenDescriptor {
            size_in_pixels,
            pixels_per_point,
        };
        user_output.expect("egui UI closure did not run")
    }

    /// Upload vertex/index/uniform data. Must run before opening the HUD pass.
    pub fn update_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Vec<wgpu::CommandBuffer> {
        self.renderer
            .update_buffers(device, queue, encoder, &self.paint_jobs, &self.screen)
    }

    /// Record the HUD draw calls into an existing pass targeting the surface.
    pub fn render(&self, pass: &mut wgpu::RenderPass<'static>) {
        self.renderer.render(pass, &self.paint_jobs, &self.screen);
    }
}
