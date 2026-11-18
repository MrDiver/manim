//! The WebGL2 renderer's deferred lighting: G-buffer and lights in, the
//! linear HDR lit layer out, one fullscreen triangle shading each pixel
//! once (shaders/webgl/deferred_lighting.wgsl; the G-buffer has one
//! sample). It also keeps the bind group the translucent meshes are lit
//! with (shaders/webgl/mesh.wgsl's group 2), as the native `LightingPass`
//! (render/draw/passes/lighting.rs) does.

use crate::error::Result;
use crate::gpu::device::{Gpu, HDR_FORMAT};
use crate::render::draw::targets::RenderTargets;
use crate::webgl::records::{
    depth_sampler, depth_sampler_entry, float_entry, record_entry, RecordTexture,
};
use crate::webgl::shadows::GlShadows;

pub struct GlLighting {
    lights: RecordTexture,
    scope_parents: RecordTexture,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    bind_group: Option<wgpu::BindGroup>,
    pub forward_layout: wgpu::BindGroupLayout,
    pub forward_group: Option<wgpu::BindGroup>,
    depth_sampler: wgpu::Sampler,
    targets: u64,
}

impl GlLighting {
    pub fn new(gpu: &Gpu) -> Result<GlLighting> {
        let layout = create_layout(&gpu.device);
        let shader = gpu.shader("webgl/deferred_lighting.wgsl", &[])?;
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("webgl lighting"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_light_pixel"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        Ok(GlLighting {
            lights: RecordTexture::new(gpu, "lights"),
            scope_parents: RecordTexture::new(gpu, "scope parents"),
            layout,
            pipeline,
            bind_group: None,
            forward_layout: create_forward_layout(&gpu.device),
            forward_group: None,
            depth_sampler: depth_sampler(&gpu.device),
            targets: u64::MAX,
        })
    }

    /// Upload lights and scope parents and bind them with the G-buffer of
    /// `targets` (generation `generation`) and the shadow maps.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        lights: &[u8],
        scope_parents: &[i32],
        frame_uniform: &wgpu::Buffer,
        targets: &RenderTargets,
        mesh_depth: &wgpu::TextureView,
        shadows: &GlShadows,
        shadows_changed: bool,
        generation: u64,
    ) {
        let mut grown = self.lights.write_all(gpu, lights);
        let parents: &[i32] = if scope_parents.is_empty() {
            &[-1]
        } else {
            scope_parents
        };
        grown |= self
            .scope_parents
            .write_all(gpu, bytemuck::cast_slice(parents));
        if !(grown || shadows_changed || self.bind_group.is_none() || generation != self.targets) {
            return;
        }
        self.targets = generation;
        let view = wgpu::BindingResource::TextureView;
        let gbuffer = &targets.gbuffer_views;
        let entries = [
            (0, frame_uniform.as_entire_binding()),
            (1, view(&self.lights.view)),
            (2, view(&gbuffer[0])),
            (3, view(&gbuffer[1])),
            (4, view(&gbuffer[2])),
            (5, view(mesh_depth)),
            (6, view(&shadows.maps_view)),
            (7, wgpu::BindingResource::Sampler(&shadows.sampler)),
            (8, view(&shadows.views.view)),
            (9, view(&gbuffer[3])),
            (10, view(&self.scope_parents.view)),
            (11, view(&shadows.transmittance_view)),
            (12, view(&shadows.translucent_depth_view)),
            (13, view(&shadows.map_depths_view)),
            (14, wgpu::BindingResource::Sampler(&self.depth_sampler)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        self.bind_group = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("webgl lighting"),
            layout: &self.layout,
            entries: &entries,
        }));
        let forward = [
            (0, view(&self.lights.view)),
            (1, view(&shadows.maps_view)),
            (2, wgpu::BindingResource::Sampler(&shadows.sampler)),
            (3, view(&shadows.views.view)),
            (4, view(&self.scope_parents.view)),
            (5, view(&shadows.transmittance_view)),
            (6, view(&shadows.translucent_depth_view)),
            (7, view(&shadows.map_depths_view)),
            (8, wgpu::BindingResource::Sampler(&self.depth_sampler)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        self.forward_group = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("webgl forward lighting"),
            layout: &self.forward_layout,
            entries: &forward,
        }));
    }

    /// Light the G-buffer into the lit layer (cleared); without meshes
    /// only clear it.
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
        has_meshes: bool,
        translucent: bool,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lighting"),
            color_attachments: &[Some(targets.lit_attachment(translucent))],
            ..Default::default()
        });
        if has_meshes {
            if let Some(group) = &self.bind_group {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

fn create_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let d2 = wgpu::TextureViewDimension::D2;
    let d2_array = wgpu::TextureViewDimension::D2Array;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgl lighting"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: fragment,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            record_entry(1, fragment),
            float_entry(2, fragment, d2),
            float_entry(3, fragment, d2),
            float_entry(4, fragment, d2),
            float_entry(5, fragment, d2),
            shadow_maps_entry(6),
            comparison_entry(7),
            record_entry(8, fragment),
            float_entry(9, fragment, d2),
            record_entry(10, fragment),
            float_entry(11, fragment, d2_array),
            float_entry(12, fragment, d2_array),
            float_entry(13, fragment, d2_array),
            depth_sampler_entry(14, fragment),
        ],
    })
}

/// shaders/webgl/mesh.wgsl's group 2.
fn create_forward_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let d2_array = wgpu::TextureViewDimension::D2Array;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgl forward lighting"),
        entries: &[
            record_entry(0, fragment),
            shadow_maps_entry(1),
            comparison_entry(2),
            record_entry(3, fragment),
            record_entry(4, fragment),
            float_entry(5, fragment, d2_array),
            float_entry(6, fragment, d2_array),
            float_entry(7, fragment, d2_array),
            depth_sampler_entry(8, fragment),
        ],
    })
}

fn shadow_maps_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn comparison_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    }
}
