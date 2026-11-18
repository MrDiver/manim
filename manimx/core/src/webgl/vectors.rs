//! The WebGL2 renderer's 2D shapes and 3D curves: the vector record pages
//! as textures (records.rs), the images fills show, and the pipelines of
//! shaders/webgl/vector.wgsl. Like the native `VectorGeometry`
//! (render/draw/geometry/vectors.rs), it draws the opaque, transparent,
//! mask and shadow lists of a frame, page by page; each draw is issued
//! directly (WebGL2 has no indirect draws; wgpu emulates `first_instance`).

use std::collections::HashMap;
use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::error::Result;
use crate::gpu::device::{shadow_depth_stencil, Gpu, ShadowStencil, COLOR_FORMAT, DEPTH_FORMAT};
use crate::render::draw::geometry::images::create_layers;
use crate::render::packet::records::{DrawIndirect, Frame};
use crate::render::packet::{DrawList, Pictures, Records, ShadowDraws};
use crate::robjects::Texture;
use crate::webgl::records::{
    depth_sampler, depth_sampler_entry, float_entry, record_entry, RecordTexture,
};

/// Record textures per page (pack/vectors.rs `Page::arenas`).
const PAGE_RECORDS: usize = 6;

/// The records of one frame's vector pages and draw lists.
pub struct VectorData<'a> {
    /// Per page: objects, instances, fill vertices, fill colors, stroke
    /// points, stroke curves.
    pub pages: Vec<[Records<'a>; 6]>,
    pub opaque: &'a DrawList,
    pub transparent: &'a DrawList,
    pub masks: &'a [DrawList],
    pub shadows: &'a [ShadowDraws],
    pub images: &'a [Arc<Texture>],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Role {
    Opaque,
    Transparent,
    Mask,
    Shadow(ShadowStencil),
}

/// A list's draws on one page.
#[derive(Clone)]
struct Run {
    page: usize,
    draws: Vec<DrawIndirect>,
}

/// The frame a pass sees through: the camera's frame uniform, or a
/// shadow map's frame at `offset` of the shadow frames.
#[derive(Clone, Copy)]
pub struct SeenFrom<'a> {
    pub frames: &'a wgpu::Buffer,
    pub offset: u64,
    pub shadow: bool,
}

struct Page {
    records: Vec<RecordTexture>,
    /// By (shadow frame, offset): the camera's frame is (false, 0).
    groups: HashMap<(bool, u64), wgpu::BindGroup>,
}

pub struct GlVectors {
    pages: Vec<Page>,
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    pipelines: HashMap<Role, wgpu::RenderPipeline>,
    opaque: Vec<Run>,
    transparent: Vec<Run>,
    masks: Vec<Vec<Run>>,
    shadows: HashMap<(i32, i32), Vec<Run>>,
    pictures: Option<(wgpu::TextureView, u64)>,
    pictures_sampler: wgpu::Sampler,
    images: wgpu::TextureView,
    image_sampler: wgpu::Sampler,
    depth_sampler: wgpu::Sampler,
    /// `[center u, center v, width, height]` per image layer (vector.wgsl's
    /// `MAX_IMAGES` of them).
    regions: wgpu::Buffer,
    image_uids: Vec<u64>,
    /// What the page groups bind besides the pages: changes when targets,
    /// pictures or images are new.
    bound: Option<(u64, u64, usize)>,
    images_generation: usize,
}

impl GlVectors {
    pub fn new(gpu: &Gpu) -> Result<GlVectors> {
        let shader = gpu.shader("webgl/vector.wgsl", &[])?;
        let layout = create_layout(&gpu.device);
        let linear = |label| {
            gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        };
        let empty = Texture::new(1, 1, vec![0; 4]);
        let (images, regions) = create_layers(&gpu.device, None, &[&empty]);
        Ok(GlVectors {
            pages: Vec::new(),
            shader,
            layout,
            pipelines: HashMap::new(),
            opaque: Vec::new(),
            transparent: Vec::new(),
            masks: Vec::new(),
            shadows: HashMap::new(),
            pictures: None,
            pictures_sampler: linear("camera views"),
            images,
            image_sampler: linear("images"),
            depth_sampler: depth_sampler(&gpu.device),
            regions: regions_buffer(gpu, &regions),
            image_uids: Vec::new(),
            bound: None,
            images_generation: 0,
        })
    }

    /// Upload the frame's records and lists. `targets` changes when the
    /// render targets (masks, mesh depth) are new.
    pub fn prepare(&mut self, gpu: &Gpu, data: &VectorData, pictures: Pictures, targets: u64) {
        self.ensure_images(gpu, data.images);
        if self
            .pictures
            .as_ref()
            .is_none_or(|(_, generation)| *generation != pictures.generation)
        {
            self.pictures = Some((pictures.array.clone(), pictures.generation));
        }
        let bound = (targets, pictures.generation, self.images_generation);
        let everything = self.bound != Some(bound);
        self.bound = Some(bound);
        while self.pages.len() < data.pages.len() {
            let names = [
                "vector objects",
                "vector instances",
                "fill vertices",
                "fill colors",
                "stroke points",
                "stroke curves",
            ];
            let records = names
                .iter()
                .map(|name| RecordTexture::new(gpu, name))
                .collect();
            self.pages.push(Page {
                records,
                groups: HashMap::new(),
            });
        }
        for (page, records) in self.pages.iter_mut().zip(&data.pages) {
            let mut grown = false;
            for (texture, records) in page.records.iter_mut().zip(records) {
                grown |= texture.write(gpu, records);
            }
            if grown || everything {
                page.groups.clear();
            }
        }
        self.opaque = runs(data.opaque);
        self.transparent = runs(data.transparent);
        self.masks = data.masks.iter().map(runs).collect();
        self.shadows.clear();
        for (scope, list, clips) in data.shadows {
            // The scope's draws in clip scope order: split them by clip.
            let mut draws = runs(list)
                .into_iter()
                .flat_map(|run| run.draws.into_iter().map(move |draw| (run.page, draw)));
            for &(clip, count) in clips {
                let mut chosen: Vec<Run> = Vec::new();
                for (page, draw) in draws.by_ref().take(count as usize) {
                    match chosen.last_mut() {
                        Some(run) if run.page == page => run.draws.push(draw),
                        _ => chosen.push(Run {
                            page,
                            draws: vec![draw],
                        }),
                    }
                }
                self.shadows.insert((*scope, clip), chosen);
            }
        }
    }

    /// Draw clip scope `scope`'s mask shapes.
    pub fn draw_mask(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        targets: Targets,
        scope: usize,
    ) {
        let runs = self.masks.get(scope).cloned().unwrap_or_default();
        self.draw(gpu, pass, Role::Mask, &runs, frame, targets);
    }

    /// Draw the opaque, then the transparent shapes.
    pub fn draw_color(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        targets: Targets,
    ) {
        let (opaque, transparent) = (self.opaque.clone(), self.transparent.clone());
        self.draw(gpu, pass, Role::Opaque, &opaque, frame, targets);
        self.draw(gpu, pass, Role::Transparent, &transparent, frame, targets);
    }

    /// The clip scopes of light scope `scope`'s casters.
    pub fn shadow_clips(&self, scope: i32) -> Vec<i32> {
        self.shadows
            .keys()
            .filter(|(light, _)| *light == scope)
            .map(|(_, clip)| *clip)
            .collect()
    }

    /// Draw the depth of light scope `scope`'s casters in clip scope `clip`
    /// (`clipped`: where the stencil equals the reference).
    pub fn draw_shadow(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        targets: Targets,
        (scope, clip, clipped): (i32, i32, bool),
    ) {
        let stencil = if clipped {
            ShadowStencil::Clipped
        } else {
            ShadowStencil::None
        };
        let runs = self
            .shadows
            .get(&(scope, clip))
            .cloned()
            .unwrap_or_default();
        self.draw(gpu, pass, Role::Shadow(stencil), &runs, frame, targets);
    }

    /// Draw clip scope `clip`'s mask into the stencil (`inner`: one more
    /// where it covers the reference).
    pub fn draw_shadow_mask(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        targets: Targets,
        (clip, inner): (i32, bool),
    ) {
        let stencil = if inner {
            ShadowStencil::InnerMask
        } else {
            ShadowStencil::Mask
        };
        let runs = self.masks.get(clip as usize).cloned().unwrap_or_default();
        self.draw(gpu, pass, Role::Shadow(stencil), &runs, frame, targets);
    }

    /// The shadow frames buffer was made again: its bind groups are stale.
    pub fn forget_shadow_groups(&mut self) {
        for page in &mut self.pages {
            page.groups.retain(|(shadow, _), _| !shadow);
        }
    }

    fn draw(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        role: Role,
        runs: &[Run],
        frame: SeenFrom,
        targets: Targets,
    ) {
        if runs.iter().all(|run| run.draws.is_empty()) {
            return;
        }
        if !self.pipelines.contains_key(&role) {
            let pipeline = self.create_pipeline(gpu, role);
            self.pipelines.insert(role, pipeline);
        }
        pass.set_pipeline(&self.pipelines[&role]);
        for run in runs {
            let key = group_key(frame);
            if !self.pages[run.page].groups.contains_key(&key) {
                let group = self.create_group(gpu, run.page, frame, targets);
                self.pages[run.page].groups.insert(key, group);
            }
            pass.set_bind_group(0, &self.pages[run.page].groups[&key], &[]);
            for draw in &run.draws {
                pass.draw(
                    draw.first_vertex..draw.first_vertex + draw.vertex_count,
                    draw.first_instance..draw.first_instance + draw.instance_count,
                );
            }
        }
    }

    fn ensure_images(&mut self, gpu: &Gpu, images: &[Arc<Texture>]) {
        let uids: Vec<u64> = images.iter().map(|image| image.uid).collect();
        if uids == self.image_uids || images.is_empty() {
            return;
        }
        let images: Vec<&Texture> = images.iter().map(|image| image.as_ref()).collect();
        let (view, regions) = create_layers(&gpu.device, Some(&gpu.queue), &images);
        self.images = view;
        self.regions = regions_buffer(gpu, &regions);
        self.image_uids = uids;
        self.images_generation += 1;
    }

    fn create_group(
        &self,
        gpu: &Gpu,
        page: usize,
        frame: SeenFrom,
        targets: Targets,
    ) -> wgpu::BindGroup {
        let view = wgpu::BindingResource::TextureView;
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: frame.frames,
                offset: frame.offset,
                size: wgpu::BufferSize::new(size_of::<Frame>() as u64),
            }),
        }];
        for (index, records) in self.pages[page].records.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + index as u32,
                resource: view(&records.view),
            });
        }
        let pictures = &self.pictures.as_ref().expect("handed in by prepare").0;
        entries.extend([
            wgpu::BindGroupEntry {
                binding: 7,
                resource: view(targets.mask_layers),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: view(targets.mesh_depth),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: view(pictures),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&self.pictures_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: view(&self.images),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::Sampler(&self.image_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: self.regions.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::Sampler(&self.depth_sampler),
            },
        ]);
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("webgl vector"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    fn create_pipeline(&self, gpu: &Gpu, role: Role) -> wgpu::RenderPipeline {
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&self.layout)],
                immediate_size: 0,
            });
        let color = |blend: bool| {
            Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: blend.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let (depth_stencil, entry_point, targets) = match role {
            Role::Shadow(stencil) => (Some(shadow_depth_stencil(stencil)), "fs_shadow", vec![]),
            Role::Mask => (None, "fs_mask", vec![color(true)]),
            // As natively: transparent draws write depth too.
            Role::Opaque | Role::Transparent => (
                Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                "fs_main",
                vec![color(role == Role::Transparent)],
            ),
        };
        gpu.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("webgl vector"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}

/// The render targets the vector bind groups bind.
#[derive(Clone, Copy)]
pub struct Targets<'a> {
    pub mask_layers: &'a wgpu::TextureView,
    /// The meshes' depth, as plain floats (DepthOnly view).
    pub mesh_depth: &'a wgpu::TextureView,
}

/// The key of a page's bind group: the frame it sees through.
fn group_key(frame: SeenFrom) -> (bool, u64) {
    (frame.shadow, frame.offset)
}

/// A list's draws, page by page.
fn runs(list: &DrawList) -> Vec<Run> {
    let draws: Vec<DrawIndirect> = bytemuck::pod_collect_to_vec(&list.bytes);
    let mut at = 0;
    list.runs
        .iter()
        .map(|&(page, count)| {
            let run = Run {
                page,
                draws: draws[at..at + count as usize].to_vec(),
            };
            at += count as usize;
            run
        })
        .collect()
}

/// Image layers a frame can show (`MAX_IMAGES` in shaders/webgl/vector.wgsl,
/// WebGL2's least texture array size).
const MAX_IMAGES: usize = 256;

/// The image regions as a uniform buffer of `MAX_IMAGES`.
fn regions_buffer(gpu: &Gpu, regions: &[[f32; 4]]) -> wgpu::Buffer {
    let mut padded = vec![[0.0f32; 4]; MAX_IMAGES];
    for (slot, region) in padded.iter_mut().zip(regions) {
        *slot = *region;
    }
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("image regions"),
            contents: bytemuck::cast_slice(&padded),
            usage: wgpu::BufferUsages::UNIFORM,
        })
}

fn create_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let vertex = wgpu::ShaderStages::VERTEX;
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let texture = |binding, dimension| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fragment,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    };
    let sampler = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: fragment,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: vertex | fragment,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    for binding in 1..=PAGE_RECORDS as u32 {
        entries.push(record_entry(binding, vertex));
    }
    entries.extend([
        texture(7, wgpu::TextureViewDimension::D2Array),
        float_entry(8, fragment, wgpu::TextureViewDimension::D2),
        texture(9, wgpu::TextureViewDimension::D2Array),
        sampler(10),
        texture(11, wgpu::TextureViewDimension::D2Array),
        sampler(12),
        wgpu::BindGroupLayoutEntry {
            binding: 13,
            visibility: fragment,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        depth_sampler_entry(14, fragment),
    ]);
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgl vector"),
        entries: &entries,
    })
}
