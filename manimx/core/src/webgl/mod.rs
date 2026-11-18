//! The WebGL2 renderer: the scenes the port sends, drawn in a browser that
//! has no WebGPU (Chrome and Chromium on Linux without Vulkan). It makes
//! the same layers as the native renderer (`LayerRenderer`), so the
//! compositing (effects, tone map, views) is the native one.
//!
//! Used directly from the native renderer: the Packer, the render targets
//! (one sample), the compositor, and every shader that runs under WebGL2.
//! Written for WebGL2, which has no storage buffers and reads no single
//! samples of a multisampled texture: the records in textures, the vector
//! and mesh geometry, the lighting and shadow passes, the drawer
//! (shaders/webgl/).

mod shader_check;

mod drawer;
mod lighting;
mod meshes;
mod records;
mod shadows;
mod vectors;

use crate::error::Result;
use crate::gpu::device::Gpu;
use crate::gpu::inspect::TextureKind;
use crate::gpu::profiler::{GpuProfiler, Instant, StageClock};
use crate::render::draw::TargetSettings;
use crate::render::pack::packer::Packer;
use crate::render::packet::records::Frame;
use crate::render::packet::{Packet, Pictures, VectorDraws};
use crate::render::renderer::{LayerRenderer, Layers};
use crate::render::settings::ViewSettings;
use crate::world::Update;
use drawer::GlDrawer;

/// The largest page of vector records, in bytes per record list: what a
/// record texture of 2048 texels a row holds in 1024 rows. (The native
/// renderer's limit, the largest storage binding, is zero under WebGL2.)
const PAGE_BYTES: u64 = 2048 * 16 * 1024;

/// The WebGL2 renderer, as `RenderPipeline` drives it (`LayerRenderer`).
pub struct GlRenderer {
    packer: Packer,
    drawer: GlDrawer,
    settings: TargetSettings,
}

impl LayerRenderer for GlRenderer {
    fn create(gpu: &Gpu, settings: TargetSettings, _page_bytes: u64) -> Result<Self> {
        Ok(GlRenderer {
            packer: Packer::with_page_bytes(PAGE_BYTES as usize),
            drawer: GlDrawer::new(gpu)?,
            // WebGL2 reads no single samples of a multisampled texture: one sample.
            settings: TargetSettings {
                samples: 1,
                ..settings
            },
        })
    }

    fn apply(&mut self, update: Update) -> Result<()> {
        self.packer.apply(update)
    }

    fn state(&self, scene: u64) -> Option<(u64, bool)> {
        self.packer.state(scene)
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.settings.width = width;
        self.settings.height = height;
    }

    fn forget(&mut self, scene: u64) {
        self.packer.forget(scene);
    }

    fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        scene: u64,
        settings: &ViewSettings,
        pictures: Pictures,
        _profiler: &mut GpuProfiler,
        clock: &mut StageClock,
    ) -> Result<Layers> {
        let size = (self.settings.width, self.settings.height);
        let start = Instant::now();
        let packet = self
            .packer
            .pack_frame(scene, &settings.pack_settings(size))?;
        clock.add("pack", start);
        let lights = packet
            .meshes
            .as_ref()
            .map_or(0, |meshes| meshes.lights.len() as u32);
        let frame = settings.camera_frame(size, lights);
        self.draw(gpu, encoder, &packet, &frame, pictures)
    }

    fn render_empty(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        pictures: Pictures,
        _profiler: &mut GpuProfiler,
    ) -> Result<Layers> {
        let packet = Packet {
            draws: VectorDraws::default(),
            scope_parents: Vec::new(),
            meshes: None,
        };
        let frame: Frame = bytemuck::Zeroable::zeroed();
        self.draw(gpu, encoder, &packet, &frame, pictures)
    }

    fn inspected(&self, _name: &str) -> Option<(wgpu::TextureView, TextureKind, (u32, u32))> {
        None
    }

    fn shadow_layers(&self) -> u32 {
        self.drawer.shadow_layers()
    }
}

impl GlRenderer {
    fn draw(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        packet: &Packet,
        frame: &Frame,
        pictures: Pictures,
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
        )?;
        Ok(Layers {
            lit: targets.lit.clone(),
            vector: targets.vector.clone(),
            mesh_depth: targets.depth_view.clone(),
            vector_depth: targets.vector_depth_view.clone(),
            frame: self.drawer.frame_uniform().clone(),
        })
    }
}
mod reference;
