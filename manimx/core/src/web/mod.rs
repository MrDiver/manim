//! The renderer in a web page: `BrowserRenderer`, the class a page's
//! JavaScript gets from the WebAssembly module (cargo feature `web`,
//! built with wasm-pack; README.md).
//!
//! A page sends it what the port sends a browser instead of pictures
//! (wire/, manimx/web/port.py `SceneUpdate`): per view of the frame, a
//! stream of encoded `Update`s and the view's settings. Each `draw`,
//! called once per animation frame, makes a frame of the views, drawn
//! over each other lowest first, with the same `RenderPipeline` and the
//! same effects (`encode_effects`) as the native build, and presents it
//! into the page's `<canvas>` at the canvas's own device pixels; nothing
//! is read back.
//!
//! ```text
//! bytes ──Decoder──▶ Update ──RenderPipeline::apply──▶ kept scene, per view
//! view bytes ──decode_view──▶ ViewSettings, per view ─┐
//! draw(): canvas size × devicePixelRatio ──resize──▶ present ──▶ canvas
//! ```
//!
//! One `Decoder` reads the updates of every view: the port encodes them
//! with one `Resolver` per stream, in view order.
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
use crate::webgl::GlRenderer;
use crate::wire::{decode_effects, decode_view, Decoder};
use crate::world::Update;

/// The compositing pipeline on the renderer the browser can run: the
/// native one on WebGPU, the WebGL2 one otherwise. Both composite alike.
enum Pipeline {
    WebGpu(Box<RenderPipeline>),
    WebGl(Box<RenderPipeline<GlRenderer>>),
}

/// `$body` with `$pipeline` bound to whichever pipeline it is.
macro_rules! with_pipeline {
    ($self:expr, $pipeline:ident => $body:expr) => {
        match $self {
            Pipeline::WebGpu($pipeline) => $body,
            Pipeline::WebGl($pipeline) => $body,
        }
    };
}

impl Pipeline {
    fn apply(&mut self, update: Update) -> crate::error::Result<()> {
        with_pipeline!(self, pipeline => pipeline.apply(update))
    }
    fn revision(&self, scene: u64) -> Option<u64> {
        with_pipeline!(self, pipeline => pipeline.revision(scene))
    }
    fn resize(&mut self, width: u32, height: u32) -> crate::error::Result<()> {
        with_pipeline!(self, pipeline => pipeline.resize(width, height))
    }
    fn forget(&mut self, scene: u64) {
        with_pipeline!(self, pipeline => pipeline.forget(scene))
    }
    fn size(&self) -> (u32, u32) {
        with_pipeline!(self, pipeline => pipeline.size())
    }
    fn present(
        &mut self,
        sub_frames: Vec<SubFrame>,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) -> crate::error::Result<()> {
        with_pipeline!(self, pipeline => pipeline.present(sub_frames, target, format))
    }
}

/// One view of the frame: the scene its updates are of (the last one
/// sent) and the settings to see it with.
#[derive(Default)]
struct ViewEntry {
    scene: Option<u64>,
    settings: Option<ViewSettings>,
    /// While a frame of several renders is put together (`beginFrame`):
    /// the update of this view's scene for the render being put together,
    /// applied when the frame is drawn, and the revision it brings.
    pending: Option<Update>,
    revision: u64,
}

#[wasm_bindgen]
pub struct BrowserRenderer {
    canvas: HtmlCanvasElement,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Arc<Gpu>,
    pipeline: Pipeline,
    decoder: Decoder,
    /// The frame's views, lowest first.
    views: Vec<ViewEntry>,
    /// Whether anything changed since the last frame drawn.
    changed: bool,
    /// The renders of a frame put together since `beginFrame`, and the
    /// scenes to forget once it is drawn (views that changed scene in it).
    frame: Option<(Vec<SubFrame>, Vec<u64>)>,
    /// Pixels to draw at whatever the canvas shows (`setPixels`: a render's
    /// output size), instead of the canvas's size on screen.
    fixed: Option<(u32, u32)>,
}

#[wasm_bindgen]
impl BrowserRenderer {
    /// A renderer drawing into `canvas`: the WebGPU device, and a
    /// pipeline with `samples` MSAA samples over `background` (straight
    /// RGBA, sRGB: `RenderConfig.background_rgba`), with the tone map and
    /// image effects in `effects` (`encode_effects`), on the GPU `gpu`
    /// asks for: "low-power" (the one built into the processor, which
    /// shows the screen on a laptop) or "high-performance" (a dedicated
    /// one), with `renderer`: "auto" (WebGPU where the browser offers it,
    /// else WebGL2) or "webgl2" (always the WebGL2 renderer).
    pub async fn create(
        canvas: HtmlCanvasElement,
        background: Vec<f32>,
        samples: u32,
        effects: Vec<u8>,
        gpu: String,
        renderer: String,
    ) -> Result<BrowserRenderer, JsError> {
        // wgpu's warnings and errors, and panics, go to the console.
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Warn);
        let preference = match gpu.as_str() {
            "low-power" => wgpu::PowerPreference::LowPower,
            "high-performance" => wgpu::PowerPreference::HighPerformance,
            other => {
                return Err(JsError::new(&format!(
                    "unknown GPU choice {other:?}; use \"low-power\" or \"high-performance\""
                )))
            }
        };
        let background: [f32; 4] = background
            .try_into()
            .map_err(|_| JsError::new("the background is four numbers: red, green, blue, alpha"))?;
        let (tone_map, effects) = decode_effects(&effects).map_err(error)?;
        // WebGPU where the browser offers an adapter, else WebGL2 (a canvas
        // takes one kind of context only, so this is decided first).
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        match renderer.as_str() {
            "auto" => {}
            "webgl2" => descriptor.backends = wgpu::Backends::GL,
            other => {
                return Err(JsError::new(&format!(
                    "unknown renderer {other:?}; use \"auto\" or \"webgl2\""
                )))
            }
        }
        let instance = wgpu::util::new_instance_with_webgpu_detection(descriptor).await;
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(error)?;
        // A page's device is neither Send nor Sync; the pipeline takes it
        // in an Arc as the native one shares its device.
        #[allow(clippy::arc_with_non_send_sync)]
        let gpu = Arc::new(
            Gpu::open_on(&instance, preference, Some(&surface))
                .await
                .map_err(error)?,
        );
        let (width, height) = device_pixels(&canvas);
        let config = surface_config(&surface, &gpu, (width, height))?;
        surface.configure(&gpu.device, &config);
        let options = PipelineOptions {
            width,
            height,
            samples,
            shadow_resolution: 2048,
            background,
            tone_map,
            effects,
            in_flight: 1,
            profile: false,
            pixel_format: PixelFormat::Rgba,
            page_bytes: None,
            gpu: preference,
        };
        let pipeline = if gpu.adapter.get_info().backend == wgpu::Backend::Gl {
            Pipeline::WebGl(Box::new(
                RenderPipeline::with_gpu(gpu.clone(), options).map_err(error)?,
            ))
        } else {
            Pipeline::WebGpu(Box::new(
                RenderPipeline::with_gpu(gpu.clone(), options).map_err(error)?,
            ))
        };
        Ok(BrowserRenderer {
            canvas,
            surface,
            config,
            gpu,
            pipeline,
            decoder: Decoder::default(),
            views: Vec::new(),
            changed: true,
            frame: None,
            fixed: None,
        })
    }

    /// Draw `width` × `height` pixels from now on, whatever size the canvas
    /// shows on screen (a render's output: the page's zoom and pixel ratio
    /// do not change it).
    #[wasm_bindgen(js_name = setPixels)]
    pub fn set_pixels(&mut self, width: u32, height: u32) {
        self.canvas.set_width(width);
        self.canvas.set_height(height);
        self.fixed = Some((width, height));
    }

    /// Start a new stream (the port's `SceneUpdate.start`: a new slide
    /// visit, a back, a reload): forget the old stream's values, views
    /// and scenes. The canvas keeps its last picture until the new
    /// stream's first update is drawn.
    pub fn restart(&mut self) {
        self.decoder = Decoder::default();
        self.set_view_count(0);
    }

    /// Show `count` views from now on (a `SceneUpdate`'s views): views
    /// past it are dropped with their scenes.
    #[wasm_bindgen(js_name = setViewCount)]
    pub fn set_view_count(&mut self, count: usize) {
        if count == self.views.len() {
            return;
        }
        for entry in self.views.drain(count.min(self.views.len())..) {
            if let Some(scene) = entry.scene {
                self.pipeline.forget(scene);
            }
        }
        self.views.resize_with(count, ViewEntry::default);
        self.changed = true;
    }

    /// Take view `index`'s next encoded `Update` (`Resolver.encode`), in
    /// stream order across the views.
    /// While a frame is put together (`beginFrame`), the update belongs to
    /// the render being put together and is applied when the frame is drawn.
    pub fn update(&mut self, index: usize, bytes: &[u8]) -> Result<(), JsError> {
        let update = self.decoder.update(bytes).map_err(error)?;
        let changes = !update.changes.is_empty();
        let entry = self.entry(index)?;
        let new_scene = entry.scene != Some(update.scene);
        let old = entry.scene.replace(update.scene);
        entry.revision = update.revision;
        let gone = old.filter(|_| new_scene);
        let update = match &mut self.frame {
            Some(_) => {
                self.views[index].pending = Some(update);
                None
            }
            None => Some(update),
        };
        self.changed |= changes || new_scene;
        match (update, gone) {
            // Put together for a frame: the old scene is forgotten once it is drawn.
            (None, gone) => {
                self.frame.as_mut().unwrap().1.extend(gone);
                Ok(())
            }
            (Some(update), gone) => {
                if let Some(old) = gone {
                    self.pipeline.forget(old);
                }
                self.pipeline.apply(update).map_err(error)
            }
        }
    }

    /// Begin a frame of several renders averaged by weight (motion blur,
    /// `RenderSamples`; renderer/samples.py says which): for each render,
    /// its views' settings and updates (`view`, `update`), then
    /// `subFrame(weight)`; at last `drawFrame`.
    #[wasm_bindgen(js_name = beginFrame)]
    pub fn begin_frame(&mut self) {
        self.frame = Some((Vec::new(), Vec::new()));
    }

    /// Close the render being put together, of weight `weight`: its views
    /// as their settings and updates stand now.
    #[wasm_bindgen(js_name = subFrame)]
    pub fn sub_frame(&mut self, weight: f32) -> Result<(), JsError> {
        let mut views = Vec::with_capacity(self.views.len());
        for entry in &mut self.views {
            let (Some(scene), Some(settings)) = (entry.scene, entry.settings.clone()) else {
                return Err(JsError::new("every view needs its scene and settings before a render"));
            };
            let update = entry.pending.take().unwrap_or(Update { scene, revision: entry.revision, changes: Vec::new() });
            views.push(View { source: ViewSource::Scene(update), settings });
        }
        let (renders, _) = self.frame.as_mut().ok_or_else(|| JsError::new("subFrame before beginFrame"))?;
        renders.push(SubFrame { weight, views });
        Ok(())
    }

    /// Draw the frame put together since `beginFrame` into the canvas, at
    /// its device pixels: its renders, each applying its updates first,
    /// averaged by their weights.
    #[wasm_bindgen(js_name = drawFrame)]
    pub fn draw_frame(&mut self) -> Result<(), JsError> {
        let (renders, forget) = self.frame.take().ok_or_else(|| JsError::new("drawFrame before beginFrame"))?;
        let size = self.pixels();
        if size != (self.config.width, self.config.height) {
            self.config.width = size.0;
            self.config.height = size.1;
            self.surface.configure(&self.gpu.device, &self.config);
            self.pipeline.resize(size.0, size.1).map_err(error)?;
        }
        if renders.is_empty() {
            return Ok(());
        }
        let texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(JsError::new(&format!("no canvas texture: {other:?}"))),
        };
        let target = texture.texture.create_view(&Default::default());
        self.pipeline
            .present(renders, &target, self.config.format)
            .map_err(error)?;
        self.gpu.queue.present(texture);
        for scene in forget {
            self.pipeline.forget(scene);
        }
        self.changed = false;
        Ok(())
    }

    /// Take view `index`'s settings (`encode_view`): the camera and
    /// render settings to see its scene with. Their size is not used.
    pub fn view(&mut self, index: usize, bytes: &[u8]) -> Result<(), JsError> {
        let (_, settings) = decode_view(bytes).map_err(error)?;
        let entry = self.entry(index)?;
        let mut new = Vec::new();
        settings.fingerprint(&mut new);
        let mut old = Vec::new();
        if let Some(view) = &entry.settings {
            view.fingerprint(&mut old);
        }
        let changed = entry.settings.is_none() || new != old;
        entry.settings = Some(settings);
        self.changed |= changed;
        Ok(())
    }

    /// Draw a frame into the canvas, at its device pixels now, if
    /// anything changed since the last one (an update, the view or the
    /// canvas's size). Call it once per animation frame. Returns whether
    /// a frame was drawn.
    pub fn draw(&mut self) -> Result<bool, JsError> {
        let size = self.pixels();
        if size != (self.config.width, self.config.height) {
            self.config.width = size.0;
            self.config.height = size.1;
            self.surface.configure(&self.gpu.device, &self.config);
            self.pipeline.resize(size.0, size.1).map_err(error)?;
            self.changed = true;
        }
        // Every view needs its scene and settings before the frame is drawn.
        let ready = (self.views.iter())
            .map(|entry| entry.scene.zip(entry.settings.clone()))
            .collect::<Option<Vec<_>>>();
        let Some(ready) = ready.filter(|views| !views.is_empty()) else {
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
        // The scenes are up to date already (`update`): their views bring
        // no changes, only the revisions they are at.
        let views = ready
            .into_iter()
            .map(|(scene, settings)| View {
                source: ViewSource::Scene(Update {
                    scene,
                    revision: self.pipeline.revision(scene).unwrap_or_default(),
                    changes: Vec::new(),
                }),
                settings,
            })
            .collect();
        let sub_frames = vec![SubFrame { weight: 1.0, views }];
        self.pipeline
            .present(sub_frames, &target, self.config.format)
            .map_err(error)?;
        self.gpu.queue.present(texture);
        self.changed = false;
        Ok(true)
    }

    /// What the frames are drawn with: "webgpu", or "webgl2" where the
    /// browser has no WebGPU (the WebGL2 renderer, webgl/).
    pub fn backend(&self) -> String {
        match self.pipeline {
            Pipeline::WebGpu(_) => "webgpu".into(),
            Pipeline::WebGl(_) => "webgl2".into(),
        }
    }

    /// The size frames are drawn at, in device pixels: `[width, height]`.
    pub fn size(&self) -> Vec<u32> {
        let (width, height) = self.pipeline.size();
        vec![width, height]
    }
}

impl BrowserRenderer {
    /// The pixels to draw at: the fixed ones, or the canvas's on screen.
    fn pixels(&self) -> (u32, u32) {
        self.fixed.unwrap_or_else(|| device_pixels(&self.canvas))
    }

    fn entry(&mut self, index: usize) -> Result<&mut ViewEntry, JsError> {
        let count = self.views.len();
        self.views
            .get_mut(index)
            .ok_or_else(|| JsError::new(&format!("view {index} of {count}")))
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
