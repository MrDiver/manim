//! The renderer in a web page: `BrowserRenderer`, the class a page's
//! JavaScript gets from the WebAssembly module (cargo feature `web`,
//! built with wasm-pack; README.md).
//!
//! A page sends it what the port sends a browser instead of pictures
//! (wire/): a stream of encoded `Update`s and a view's settings. Each
//! `draw`, called once per animation frame, makes a frame of them with
//! the same `RenderPipeline` as the native build and presents it into
//! the page's `<canvas>`, at the canvas's own device pixels; nothing is
//! read back.
//!
//! ```text
//! bytes ──Decoder──▶ Update ──RenderPipeline::apply──▶ kept scene
//! view bytes ──decode_view──▶ ViewSettings ─┐
//! draw(): canvas size × devicePixelRatio ──resize──▶ present ──▶ canvas
//! ```
//!
//! The size a view message carries is not used: the picture is as large
//! as the canvas shows it, so it is sharp at any size and zoom.

use std::sync::Arc;

use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

use crate::composite::frames::{PipelineOptions, RenderPipeline, SubFrame, View, ViewSource};
use crate::composite::output::PixelFormat;
use crate::gpu::device::Gpu;
use crate::render::settings::ViewSettings;
use crate::wire::{decode_view, Decoder};
use crate::world::Update;

/// The `ToneMapOperator` the native pipeline uses without a `ToneMap`
/// effect (manimx/renderer/effects.py: `ToneMap()`, PBR_NEUTRAL).
const DEFAULT_TONE_MAP: u32 = 1;

#[wasm_bindgen]
pub struct BrowserRenderer {
    canvas: HtmlCanvasElement,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Arc<Gpu>,
    pipeline: RenderPipeline,
    decoder: Decoder,
    /// The scene the updates are of (the last one sent).
    scene: Option<u64>,
    view: Option<ViewSettings>,
    /// Whether anything changed since the last frame drawn.
    changed: bool,
}

#[wasm_bindgen]
impl BrowserRenderer {
    /// A renderer drawing into `canvas`: the WebGPU device, and a
    /// pipeline with `samples` MSAA samples over `background` (straight
    /// RGBA, sRGB: `RenderConfig.background_rgba`).
    pub async fn create(
        canvas: HtmlCanvasElement,
        background: Vec<f32>,
        samples: u32,
    ) -> Result<BrowserRenderer, JsError> {
        let background: [f32; 4] = background
            .try_into()
            .map_err(|_| JsError::new("the background is four numbers: red, green, blue, alpha"))?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(error)?;
        // A page's device is neither Send nor Sync; the pipeline takes it
        // in an Arc as the native one shares its device.
        #[allow(clippy::arc_with_non_send_sync)]
        let gpu = Arc::new(
            Gpu::open_on(
                &instance,
                wgpu::PowerPreference::HighPerformance,
                Some(&surface),
            )
            .await
            .map_err(error)?,
        );
        let (width, height) = device_pixels(&canvas);
        let config = surface_config(&surface, &gpu, (width, height))?;
        surface.configure(&gpu.device, &config);
        let pipeline = RenderPipeline::with_gpu(
            gpu.clone(),
            PipelineOptions {
                width,
                height,
                samples,
                shadow_resolution: 2048,
                background,
                tone_map: DEFAULT_TONE_MAP,
                effects: Vec::new(),
                in_flight: 1,
                profile: false,
                pixel_format: PixelFormat::Rgba,
                page_bytes: None,
                gpu: wgpu::PowerPreference::HighPerformance,
            },
        )
        .map_err(error)?;
        Ok(BrowserRenderer {
            canvas,
            surface,
            config,
            gpu,
            pipeline,
            decoder: Decoder::default(),
            scene: None,
            view: None,
            changed: true,
        })
    }

    /// Start a new stream (the port's `SceneUpdate.start`: a new slide
    /// visit, a reload): forget the old stream's values and its scene.
    /// The canvas keeps its last picture until the new stream's first
    /// update is drawn.
    pub fn restart(&mut self) {
        self.decoder = Decoder::default();
        if let Some(scene) = self.scene.take() {
            self.pipeline.forget(scene);
        }
        self.changed = true;
    }

    /// Take one encoded `Update` (`Resolver.encode`), in stream order.
    pub fn update(&mut self, bytes: &[u8]) -> Result<(), JsError> {
        let update = self.decoder.update(bytes).map_err(error)?;
        self.changed |= !update.changes.is_empty() || self.scene != Some(update.scene);
        self.scene = Some(update.scene);
        self.pipeline.apply(update).map_err(error)
    }

    /// Take a view's settings (`encode_view`): the camera and render
    /// settings to see the scene with. Its size is not used.
    pub fn view(&mut self, bytes: &[u8]) -> Result<(), JsError> {
        let (_, settings) = decode_view(bytes).map_err(error)?;
        let mut new = Vec::new();
        settings.fingerprint(&mut new);
        let mut old = Vec::new();
        if let Some(view) = &self.view {
            view.fingerprint(&mut old);
        }
        self.changed |= self.view.is_none() || new != old;
        self.view = Some(settings);
        Ok(())
    }

    /// Draw a frame into the canvas, at its device pixels now, if
    /// anything changed since the last one (an update, the view or the
    /// canvas's size). Call it once per animation frame. Returns whether
    /// a frame was drawn.
    pub fn draw(&mut self) -> Result<bool, JsError> {
        let size = device_pixels(&self.canvas);
        if size != (self.config.width, self.config.height) {
            self.config.width = size.0;
            self.config.height = size.1;
            self.surface.configure(&self.gpu.device, &self.config);
            self.pipeline.resize(size.0, size.1).map_err(error)?;
            self.changed = true;
        }
        let (Some(scene), Some(settings)) = (self.scene, self.view.clone()) else {
            return Ok(false);
        };
        if !self.changed {
            return Ok(false);
        }
        let texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(JsError::new(&format!("no canvas texture: {other:?}"))),
        };
        let target = texture.texture.create_view(&Default::default());
        // The scene is up to date already (`update`): its view brings no
        // changes, only the revision it is at.
        let revision = self.pipeline.revision(scene).unwrap_or_default();
        let sub_frames = vec![SubFrame {
            weight: 1.0,
            views: vec![View {
                source: ViewSource::Scene(Update {
                    scene,
                    revision,
                    changes: Vec::new(),
                }),
                settings,
            }],
        }];
        self.pipeline
            .present(sub_frames, &target, self.config.format)
            .map_err(error)?;
        self.gpu.queue.present(texture);
        self.changed = false;
        Ok(true)
    }

    /// The size frames are drawn at, in device pixels: `[width, height]`.
    pub fn size(&self) -> Vec<u32> {
        let (width, height) = self.pipeline.size();
        vec![width, height]
    }
}

/// The canvas's size on screen in device pixels (CSS pixels times the
/// device pixel ratio), and its drawing buffer set to it.
fn device_pixels(canvas: &HtmlCanvasElement) -> (u32, u32) {
    let ratio = web_sys::window().map_or(1.0, |window| window.device_pixel_ratio());
    let width = ((canvas.client_width() as f64 * ratio).round() as u32).max(1);
    let height = ((canvas.client_height() as f64 * ratio).round() as u32).max(1);
    if canvas.width() != width {
        canvas.set_width(width);
    }
    if canvas.height() != height {
        canvas.set_height(height);
    }
    (width, height)
}

/// The canvas's configuration: a format without sRGB encoding (the frame
/// is finished into sRGB values, finalize.wgsl), opaque when the browser
/// allows it.
fn surface_config(
    surface: &wgpu::Surface<'_>,
    gpu: &Gpu,
    size: (u32, u32),
) -> Result<wgpu::SurfaceConfiguration, JsError> {
    let capabilities = surface.get_capabilities(&gpu.adapter);
    let format = capabilities
        .formats
        .iter()
        .copied()
        .find(|format: &wgpu::TextureFormat| !format.is_srgb())
        .ok_or_else(|| JsError::new("the canvas offers no format without sRGB encoding"))?;
    let alpha_mode = if capabilities
        .alpha_modes
        .contains(&wgpu::CompositeAlphaMode::Opaque)
    {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        capabilities.alpha_modes[0]
    };
    Ok(wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: size.0,
        height: size.1,
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode,
        view_formats: Vec::new(),
        // sRGB values as written: the frame is finished into them.
        color_space: wgpu::SurfaceColorSpace::Auto,
    })
}

fn error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}
