//! The WebGL2 renderer's shadow maps: one depth layer per shadow view, the
//! layers translucent casters tint, and drawing the casters into them. It
//! follows the native `ShadowPass` (render/draw/passes/shadow.rs): the same
//! frames, layers, clip-scope stencil and translucent tint. What differs:
//! the shadow views are a record texture, the maps have a second view as
//! plain floats (GLSL reads no depth texture texel by texel), and every
//! array has at least two layers and never six square ones, so WebGL2 sees
//! an array (`array_layers`).

use crate::gpu::buffer::GrowableBuffer;
use crate::gpu::device::{
    array_layers, Gpu, SHADOW_FORMAT, TRANSLUCENT_DEPTH_FORMAT, TRANSMITTANCE_FORMAT,
};
use crate::render::packet::records::{Frame, ShadowView};
use crate::render::packet::{ShadowViews, NO_CLIP};
use crate::webgl::meshes::{GlMeshes, ShadowPart};
use crate::webgl::records::RecordTexture;
use crate::webgl::vectors::{GlVectors, SeenFrom, Targets};

/// Bytes between two shadow frames (a uniform offset must be a multiple of 256).
const FRAME_STRIDE: usize = 512;
/// The largest stencil value: masks of more nested clip scopes start over.
const STENCIL_MAX: u32 = 255;
/// The translucent depth where no translucent caster is (half float max).
const NO_TRANSLUCENT_DEPTH: f64 = 65504.0;

pub struct GlShadows {
    frames: GrowableBuffer,
    pub views: RecordTexture,
    pub sampler: wgpu::Sampler,
    maps: wgpu::Texture,
    /// For comparison (depth).
    pub maps_view: wgpu::TextureView,
    /// The same depths as plain floats.
    pub map_depths_view: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    pub transmittance_view: wgpu::TextureView,
    pub translucent_depth_view: wgpu::TextureView,
    translucent_layers: Vec<(wgpu::TextureView, wgpu::TextureView)>,
    tinted: Vec<bool>,
    resolution: u32,
    scopes: Vec<i32>,
    draw_layers: Vec<usize>,
}

impl GlShadows {
    pub fn new(gpu: &Gpu) -> GlShadows {
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (maps, maps_view, map_depths_view, layers) = create_maps(&gpu.device, 1, 1);
        let (transmittance_view, translucent_depth_view, translucent_layers) =
            create_translucency(&gpu.device, 1, 1);
        GlShadows {
            frames: GrowableBuffer::new(&gpu.device, "shadow frames", wgpu::BufferUsages::UNIFORM),
            views: RecordTexture::new(gpu, "shadow views"),
            sampler,
            maps,
            maps_view,
            map_depths_view,
            layers,
            transmittance_view,
            translucent_depth_view,
            translucent_layers,
            tinted: vec![true],
            resolution: 1,
            scopes: Vec::new(),
            draw_layers: Vec::new(),
        }
    }

    pub fn layer_count(&self) -> u32 {
        self.scopes.len() as u32
    }

    /// Upload the frame's shadow frames and views; returns whether
    /// anything bound elsewhere changed (frames buffer, views, maps).
    pub fn prepare(&mut self, gpu: &Gpu, shadows: &ShadowViews, resolution: u32) -> bool {
        let count = shadows.frames.len();
        self.scopes = shadows.scopes.clone();
        let mut frames = vec![0u8; FRAME_STRIDE * count.max(1)];
        for (index, frame) in shadows.frames.iter().enumerate() {
            frames[index * FRAME_STRIDE..index * FRAME_STRIDE + size_of::<Frame>()]
                .copy_from_slice(bytemuck::bytes_of(frame));
        }
        let mut changed = self.frames.upload(&gpu.device, &gpu.queue, &frames);
        let views: Vec<ShadowView> = if count > 0 {
            shadows.views.clone()
        } else {
            vec![bytemuck::Zeroable::zeroed()]
        };
        changed |= self.views.write_all(gpu, bytemuck::cast_slice(&views));
        if count == 0 {
            self.draw_layers.clear();
            return changed;
        }
        let recreated = self.ensure_maps(gpu, resolution, count as u32);
        self.draw_layers = (0..count)
            .filter(|&layer| recreated || shadows.changed.get(layer).copied().unwrap_or(true))
            .collect();
        changed || recreated
    }

    /// Draw the casters of every changed layer: per clip scope, its mask
    /// chain into the stencil, then the casters where it matches.
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        meshes: &mut GlMeshes,
        vectors: &mut GlVectors,
        targets: Targets,
        scope_parents: &[i32],
    ) {
        let frames = &self.frames.buffer;
        for &layer in &self.draw_layers {
            let frame = SeenFrom {
                frames,
                offset: (layer * FRAME_STRIDE) as u64,
                shadow: true,
            };
            let mut pass = self.begin(encoder, layer, true);
            let scope = self.scopes[layer];
            let mut clips = meshes.shadow_clips(scope);
            clips.extend(vectors.shadow_clips(scope));
            clips.sort();
            clips.dedup();
            let mut reference = 0u32;
            let around_light = mask_chain(scope, scope_parents).len();
            for clip in clips {
                let chain = mask_chain(clip, scope_parents).split_off(around_light);
                if !chain.is_empty() {
                    if reference + chain.len() as u32 > STENCIL_MAX {
                        drop(pass);
                        pass = self.begin(encoder, layer, false);
                        reference = 0;
                    }
                    reference += 1;
                    pass.set_stencil_reference(reference);
                    vectors.draw_shadow_mask(gpu, &mut pass, frame, targets, (chain[0], false));
                    for &inner in &chain[1..] {
                        pass.set_stencil_reference(reference);
                        vectors.draw_shadow_mask(gpu, &mut pass, frame, targets, (inner, true));
                        reference += 1;
                    }
                    pass.set_stencil_reference(reference);
                }
                let clipped = !chain.is_empty();
                meshes.draw_shadow(
                    gpu,
                    &mut pass,
                    frame,
                    targets.mask_layers,
                    (scope, clip, clipped),
                );
                vectors.draw_shadow(gpu, &mut pass, frame, targets, (scope, clip, clipped));
            }
            drop(pass);
            let tinted = meshes.has_translucent_shadows(scope);
            if tinted || self.tinted[layer] {
                for part in [ShadowPart::Transmittance, ShadowPart::TranslucentDepth] {
                    let mut pass = self.begin_translucent(encoder, layer, part);
                    if tinted {
                        meshes.draw_translucent_shadow(gpu, &mut pass, frame, targets.mask_layers, scope, part);
                    }
                }
            }
            self.tinted[layer] = tinted;
        }
    }

    fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        layer: usize,
        clear_depth: bool,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadows"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.layers[layer],
                depth_ops: Some(wgpu::Operations {
                    load: if clear_depth {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            ..Default::default()
        })
    }

    /// A pass drawing into one part of layer `layer` (cleared), the other
    /// target left out (WebGL2 blends every target of a pass alike).
    fn begin_translucent<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        layer: usize,
        part: ShadowPart,
    ) -> wgpu::RenderPass<'e> {
        let (transmittance, depth) = &self.translucent_layers[layer];
        let clear = |view, value| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: value,
                        g: value,
                        b: value,
                        a: value,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("translucent shadows"),
            color_attachments: &match part {
                ShadowPart::Transmittance => [clear(transmittance, 1.0), None],
                ShadowPart::TranslucentDepth => [None, clear(depth, NO_TRANSLUCENT_DEPTH)],
            },
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.layers[layer],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            ..Default::default()
        })
    }

    fn ensure_maps(&mut self, gpu: &Gpu, resolution: u32, layers: u32) -> bool {
        if self.resolution == resolution && self.layers.len() as u32 >= layers {
            return false;
        }
        let layers = layers.max(self.layers.len() as u32);
        (self.maps, self.maps_view, self.map_depths_view, self.layers) =
            create_maps(&gpu.device, resolution, layers);
        (
            self.transmittance_view,
            self.translucent_depth_view,
            self.translucent_layers,
        ) = create_translucency(&gpu.device, resolution, layers);
        self.tinted = vec![true; layers as usize];
        self.resolution = resolution;
        true
    }
}

/// The maps: a depth-stencil array, its depth for comparison and as plain
/// floats, and one view per layer to draw into.
fn create_maps(
    device: &wgpu::Device,
    resolution: u32,
    layers: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::TextureView,
    Vec<wgpu::TextureView>,
) {
    let maps = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow maps"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: array_layers(layers, (resolution, resolution)),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth = || {
        maps.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        })
    };
    let layer_views = (0..layers)
        .map(|layer| {
            maps.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    let (compare, floats) = (depth(), depth());
    (maps, compare, floats, layer_views)
}

fn create_translucency(
    device: &wgpu::Device,
    resolution: u32,
    layers: u32,
) -> (
    wgpu::TextureView,
    wgpu::TextureView,
    Vec<(wgpu::TextureView, wgpu::TextureView)>,
) {
    let array = |label, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: array_layers(layers, (resolution, resolution)),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let transmittance = array("shadow transmittance", TRANSMITTANCE_FORMAT);
    let depth = array("shadow translucent depth", TRANSLUCENT_DEPTH_FORMAT);
    let whole = |texture: &wgpu::Texture| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
    };
    let layer = |texture: &wgpu::Texture, layer| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };
    let layers = (0..layers)
        .map(|index| (layer(&transmittance, index), layer(&depth, index)))
        .collect();
    (whole(&transmittance), whole(&depth), layers)
}

/// Clip scope `clip` and the scopes around it, outermost first.
fn mask_chain(mut clip: i32, scope_parents: &[i32]) -> Vec<i32> {
    let mut chain = Vec::new();
    while clip != NO_CLIP {
        chain.push(clip);
        clip = scope_parents[clip as usize];
    }
    chain.reverse();
    chain
}
