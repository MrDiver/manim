//! The WebGL2 renderer's drawer: a view's packet in, the lit and vector
//! layers out, in the native drawer's order (render/draw/mod.rs): shadows,
//! masks, G-buffer, lighting, vectors, translucent meshes. The render
//! targets are the native ones with one sample (render/draw/targets.rs).

use crate::error::Result;
use crate::gpu::device::{array_layers, Gpu};
use crate::render::draw::targets::RenderTargets;
use crate::render::draw::TargetSettings;
use crate::render::packet::records::Frame;
use crate::render::packet::{Packet, Pictures, Uploads};
use crate::webgl::lighting::GlLighting;
use crate::webgl::meshes::{GlMeshes, MeshData};
use crate::webgl::shadows::GlShadows;
use crate::webgl::vectors::{GlVectors, SeenFrom, Targets, VectorData};

pub struct GlDrawer {
    frame_uniform: wgpu::Buffer,
    vectors: GlVectors,
    meshes: GlMeshes,
    lighting: GlLighting,
    shadows: GlShadows,
    targets: Option<RenderTargets>,
    /// Increases whenever the targets are made again.
    generation: u64,
    /// Whether the G-buffer and lit layer are known to be empty since the
    /// targets of this generation were made.
    empty_3d: Option<u64>,
}

impl GlDrawer {
    pub fn new(gpu: &Gpu) -> Result<GlDrawer> {
        Ok(GlDrawer {
            frame_uniform: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame"),
                size: size_of::<Frame>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            vectors: GlVectors::new(gpu)?,
            meshes: GlMeshes::new(gpu)?,
            lighting: GlLighting::new(gpu)?,
            shadows: GlShadows::new(gpu),
            targets: None,
            generation: 0,
            empty_3d: None,
        })
    }

    pub fn frame_uniform(&self) -> &wgpu::Buffer {
        &self.frame_uniform
    }

    pub fn shadow_layers(&self) -> u32 {
        self.shadows.layer_count()
    }

    /// Draw `packet` (its records in `uploads`, camera views showing
    /// `pictures`) seen with `frame` into the targets.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        packet: &Packet,
        uploads: Uploads,
        pictures: Pictures,
        frame: &Frame,
        settings: TargetSettings,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<&RenderTargets> {
        self.ensure_targets(gpu, settings, packet.scope_parents.len() as u32);
        let generation = self.generation;
        let targets = self.targets.as_ref().unwrap();
        let has_meshes = packet.meshes.is_some();
        let clear_3d = !has_meshes && self.empty_3d != Some(generation);
        gpu.queue
            .write_buffer(&self.frame_uniform, 0, bytemuck::bytes_of(frame));
        let camera = SeenFrom {
            frames: &self.frame_uniform,
            offset: 0,
            shadow: false,
        };
        let bound = Targets {
            mask_layers: &targets.mask_layers_view,
            mesh_depth: &targets.depth_view,
        };

        let Uploads {
            vector_pages,
            meshes: mesh_records,
        } = uploads;
        let data = VectorData {
            pages: vector_pages,
            opaque: &packet.draws.opaque,
            transparent: &packet.draws.transparent,
            masks: &packet.draws.masks,
            shadows: &packet.draws.shadows,
            images: &packet.draws.images,
        };
        self.vectors.prepare(gpu, &data, pictures, generation);

        if let (Some(meshes), Some([vertices, indices])) = (&packet.meshes, mesh_records) {
            let data = MeshData {
                objects: bytemuck::cast_slice(&meshes.output.objects),
                materials: bytemuck::cast_slice(&meshes.output.materials),
                vertices,
                indices,
                groups: &meshes.output.groups,
                translucent: &meshes.output.translucent,
                translucent_shadow_draws: &meshes.output.translucent_shadow_draws,
                shadow_draws: &meshes.output.shadow_draws,
            };
            self.meshes.prepare(gpu, &data, generation)?;
            let shadows_changed =
                self.shadows
                    .prepare(gpu, &meshes.shadows, settings.shadow_resolution);
            if shadows_changed {
                self.meshes.forget_shadow_groups();
                self.vectors.forget_shadow_groups();
            }
            self.lighting.prepare(
                gpu,
                bytemuck::cast_slice(&meshes.lights),
                &packet.scope_parents,
                &self.frame_uniform,
                targets,
                &targets.depth_view,
                &self.shadows,
                shadows_changed,
                generation,
            );
            self.shadows.draw(
                gpu,
                encoder,
                &mut self.meshes,
                &mut self.vectors,
                bound,
                &packet.scope_parents,
            );
        }

        // Masks: each clip scope drawn into the scratch target, copied into its layer.
        for scope in 0..packet.scope_parents.len() {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mask"),
                    color_attachments: &[Some(targets.mask_attachment())],
                    ..Default::default()
                });
                self.vectors.draw_mask(gpu, &mut pass, camera, bound, scope);
            }
            targets.copy_mask_to_layer(encoder, scope as u32);
        }

        let translucent = has_meshes && self.meshes.has_translucent();
        if has_meshes || clear_3d {
            {
                let attachments = targets.gbuffer_attachments();
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("geometry"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: Some(targets.depth_attachment()),
                    ..Default::default()
                });
                if has_meshes {
                    self.meshes
                        .draw_gbuffer(gpu, &mut pass, camera, bound.mask_layers);
                }
            }
            self.lighting
                .draw(encoder, targets, has_meshes, translucent);
        }
        self.empty_3d = if has_meshes { None } else { Some(generation) };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vectors"),
                color_attachments: &[Some(targets.vector_attachment())],
                depth_stencil_attachment: Some(targets.vector_depth_attachment()),
                ..Default::default()
            });
            self.vectors.draw_color(gpu, &mut pass, camera, bound);
        }

        if translucent {
            if let Some(group) = &self.lighting.forward_group {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("translucent"),
                    color_attachments: &[Some(targets.lit_over_attachment())],
                    depth_stencil_attachment: Some(targets.depth_test_attachment()),
                    ..Default::default()
                });
                self.meshes.draw_translucent(
                    gpu,
                    &mut pass,
                    camera,
                    bound.mask_layers,
                    &self.lighting.forward_layout,
                    group,
                );
            }
        }
        Ok(targets)
    }

    /// Targets of `settings`' size with one sample and room for
    /// `mask_count` clip scopes (as many layers as WebGL2 needs to see an
    /// array).
    fn ensure_targets(&mut self, gpu: &Gpu, settings: TargetSettings, mask_count: u32) {
        let size = (settings.width, settings.height);
        let fits = self
            .targets
            .as_ref()
            .is_some_and(|t| (t.width, t.height) == size && t.mask_capacity >= mask_count);
        if !fits {
            let mut capacity = self.targets.as_ref().map_or(1, |t| t.mask_capacity);
            if capacity < mask_count {
                capacity = mask_count.max(2 * capacity);
            }
            let capacity = array_layers(capacity, size);
            self.targets = Some(RenderTargets::new(&gpu.device, size.0, size.1, 1, capacity));
            self.generation += 1;
        }
    }
}
