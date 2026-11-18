//! `Renderer`: the wgpu renderer as the compositor drives it. It is sent
//! scenes (`apply`, their `Update`s), keeps what it needs of them until
//! told to `forget` them, and renders one scene seen with a view's
//! settings into layers (`render`):
//!
//! ```text
//! Update ──apply──▶ Packer ──Packet + Uploads──▶ Drawer ──▶ Layers
//! ```
//!
//! The layers are the renderer's own textures, valid until its next
//! render; the compositor (composite/) turns them into frames.

use crate::error::Result;
use crate::gpu::device::Gpu;
use crate::gpu::inspect::TextureKind;
use crate::gpu::profiler::{GpuProfiler, Instant, StageClock};
use crate::render::draw::{Drawer, TargetSettings};
use crate::render::pack::packer::Packer;
use crate::render::packet::records::Frame;
use crate::render::packet::{Packet, Pictures, VectorDraws};
use crate::render::settings::ViewSettings;
use crate::world::Update;

/// What one render made: the lit layer (meshes, linear HDR), the vector
/// layer (shapes and curves, premultiplied), the depth of each, and the
/// camera's `Frame` uniform they were drawn with (effects read it).
pub struct Layers {
    pub lit: wgpu::Texture,
    pub vector: wgpu::Texture,
    pub mesh_depth: wgpu::TextureView,
    pub vector_depth: wgpu::TextureView,
    pub frame: wgpu::Buffer,
}

pub struct Renderer {
    packer: Packer,
    drawer: Drawer,
    settings: TargetSettings,
}

impl Renderer {
    /// A renderer of layers of `settings`' size and sampling, whose
    /// vector record pages hold at most `page_bytes` per buffer.
    pub fn new(gpu: &Gpu, settings: TargetSettings, page_bytes: u64) -> Result<Renderer> {
        Ok(Renderer {
            packer: Packer::with_page_bytes(page_bytes as usize),
            drawer: Drawer::new(gpu, page_bytes)?,
            settings,
        })
    }

    /// Bring what is kept of `update`'s scene up to date.
    pub fn apply(&mut self, update: Update) -> Result<()> {
        self.packer.apply(update)
    }

    /// The revision of what is kept of `scene` and whether what it shows
    /// may change with the time alone; None for a scene not sent yet.
    pub fn state(&self, scene: u64) -> Option<(u64, bool)> {
        self.packer.state(scene)
    }

    /// Render layers of `width` x `height` pixels from now on (a canvas
    /// that changed size). What is kept of the scenes stays; the targets
    /// are made again at the next render.
    #[cfg_attr(not(feature = "web"), allow(dead_code))]
    pub fn resize(&mut self, width: u32, height: u32) {
        self.settings.width = width;
        self.settings.height = height;
    }

    /// Drop everything kept for `scene`.
    pub fn forget(&mut self, scene: u64) {
        self.packer.forget(scene);
    }

    /// Render `scene` seen with `settings` into the layers, its camera
    /// views' shapes showing `pictures`. The passes are recorded into
    /// `encoder`, which the caller submits.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        scene: u64,
        settings: &ViewSettings,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
        clock: &mut StageClock,
    ) -> Result<Layers> {
        let size = (self.settings.width, self.settings.height);
        let start = Instant::now();
        let packet = self
            .packer
            .pack_frame(scene, &settings.pack_settings(size))?;
        clock.add("pack", start);
        let light_count = packet
            .meshes
            .as_ref()
            .map_or(0, |meshes| meshes.lights.len() as u32);
        let frame = settings.camera_frame(size, light_count);
        let start = Instant::now();
        let layers = self.draw(gpu, encoder, &packet, &frame, pictures, profiler);
        clock.add("draw (upload, record)", start);
        layers
    }

    /// The layers of nothing: an empty scene.
    pub fn render_empty(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
    ) -> Result<Layers> {
        let packet = Packet {
            draws: VectorDraws::default(),
            scope_parents: Vec::new(),
            meshes: None,
        };
        let frame: Frame = bytemuck::Zeroable::zeroed();
        self.draw(gpu, encoder, &packet, &frame, pictures, profiler)
    }

    fn draw(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        packet: &Packet,
        frame: &Frame,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
    ) -> Result<Layers> {
        let uploads = self.packer.uploads(packet.meshes.is_some());
        let targets = self.drawer.draw(
            gpu,
            packet,
            uploads,
            pictures,
            frame,
            self.settings,
            encoder,
            profiler,
        )?;
        Ok(Layers {
            lit: targets.lit.clone(),
            vector: targets.vector.clone(),
            mesh_depth: targets.depth_view.clone(),
            vector_depth: targets.vector_depth_view.clone(),
            frame: self.drawer.frame_uniform().clone(),
        })
    }

    /// A texture of the last render to look at (gpu/inspect.rs), by name.
    pub fn inspected(&self, name: &str) -> Option<(wgpu::TextureView, TextureKind, (u32, u32))> {
        self.drawer.inspected(name)
    }

    /// How many shadow map layers the last render drew into.
    pub fn shadow_layers(&self) -> u32 {
        self.drawer.shadow_layers()
    }
}

/// What makes a view's layers for the compositor (`RenderPipeline`): this
/// renderer, or the WebGL2 one (webgl/) where a browser has no WebGPU.
/// Both are sent scenes, keep them until told to forget them, and render
/// one into `Layers`.
pub trait LayerRenderer: Sized {
    /// A renderer of layers of `settings`' size and sampling, whose
    /// vector record pages hold at most `page_bytes` per buffer.
    fn create(gpu: &Gpu, settings: TargetSettings, page_bytes: u64) -> Result<Self>;
    fn apply(&mut self, update: Update) -> Result<()>;
    fn state(&self, scene: u64) -> Option<(u64, bool)>;
    fn resize(&mut self, width: u32, height: u32);
    fn forget(&mut self, scene: u64);
    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        scene: u64,
        settings: &ViewSettings,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
        clock: &mut StageClock,
    ) -> Result<Layers>;
    fn render_empty(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
    ) -> Result<Layers>;
    fn inspected(&self, name: &str) -> Option<(wgpu::TextureView, TextureKind, (u32, u32))>;
    fn shadow_layers(&self) -> u32;
}

impl LayerRenderer for Renderer {
    fn create(gpu: &Gpu, settings: TargetSettings, page_bytes: u64) -> Result<Self> {
        Renderer::new(gpu, settings, page_bytes)
    }
    fn apply(&mut self, update: Update) -> Result<()> {
        Renderer::apply(self, update)
    }
    fn state(&self, scene: u64) -> Option<(u64, bool)> {
        Renderer::state(self, scene)
    }
    fn resize(&mut self, width: u32, height: u32) {
        Renderer::resize(self, width, height)
    }
    fn forget(&mut self, scene: u64) {
        Renderer::forget(self, scene)
    }
    fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        scene: u64,
        settings: &ViewSettings,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
        clock: &mut StageClock,
    ) -> Result<Layers> {
        Renderer::render(self, gpu, encoder, scene, settings, pictures, profiler, clock)
    }
    fn render_empty(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pictures: Pictures,
        profiler: &mut GpuProfiler,
    ) -> Result<Layers> {
        Renderer::render_empty(self, gpu, encoder, pictures, profiler)
    }
    fn inspected(&self, name: &str) -> Option<(wgpu::TextureView, TextureKind, (u32, u32))> {
        Renderer::inspected(self, name)
    }
    fn shadow_layers(&self) -> u32 {
        Renderer::shadow_layers(self)
    }
}
