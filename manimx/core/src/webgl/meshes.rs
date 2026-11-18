//! The WebGL2 renderer's meshes (`RShape3D`, `RParticles`): objects and
//! materials as record textures, the vertices as a vertex buffer, the
//! material textures, and the pipelines of shaders/webgl/mesh.wgsl for the
//! G-buffer, translucent (forward) and shadow passes. Like the native
//! `MeshGeometry` (render/draw/geometry/meshes.rs), each draw is issued
//! directly; WebGL2 has no base vertex, so each binds the vertex buffer
//! from its mesh's first vertex.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use crate::error::Result;
use crate::gpu::buffer::{GrowableBuffer, Records};
use crate::gpu::device::{
    shadow_depth_stencil, Gpu, ShadowStencil, DEPTH_FORMAT, GBUFFER_FORMATS, HDR_FORMAT,
    SHADOW_FORMAT, TRANSLUCENT_DEPTH_FORMAT, TRANSMITTANCE_FORMAT,
};
use crate::render::draw::geometry::meshes::{upload_texture, SLOT_DEFAULT, SLOT_IS_SRGB};
use crate::render::draw::geometry::textures::mip_levels;
use crate::render::packet::records::{DrawIndexed, Frame, MeshVertex};
use crate::render::packet::{DrawGroup, ShadowList};
use crate::robjects::values::DEFAULT_SURFACE_SHADER;
use crate::robjects::SurfaceShader;
use crate::webgl::records::{record_entry, RecordTexture};
use crate::webgl::vectors::SeenFrom;

const VERTEX_SIZE: u64 = size_of::<MeshVertex>() as u64;

/// One part of a shadow layer that translucent casters draw into.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ShadowPart {
    /// The light let through, multiplied.
    Transmittance = 0,
    /// The distance of the nearest translucent caster.
    TranslucentDepth = 1,
}

/// The meshes of one frame.
pub struct MeshData<'a> {
    pub objects: &'a [u8],
    pub materials: &'a [u8],
    pub vertices: Records<'a>,
    pub indices: Records<'a>,
    pub groups: &'a [DrawGroup],
    pub translucent: &'a [(usize, DrawIndexed)],
    pub translucent_shadow_draws: &'a [ShadowList<DrawIndexed>],
    pub shadow_draws: &'a [ShadowList<DrawIndexed>],
}

/// A material group's textures (their uids, 0: the slot's default) and
/// surface shader (uid, 0: none).
type GroupKey = (Vec<u64>, u64);

pub struct GlMeshes {
    objects: RecordTexture,
    materials: RecordTexture,
    vertices: GrowableBuffer,
    indices: GrowableBuffer,
    shader: wgpu::ShaderModule,
    scene_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    defaults: Vec<wgpu::TextureView>,
    textures: HashMap<(u64, bool), wgpu::TextureView>,
    material_groups: HashMap<Vec<u64>, wgpu::BindGroup>,
    surface_shaders: HashMap<u64, wgpu::ShaderModule>,
    /// By surface shader uid.
    gbuffer_pipelines: HashMap<u64, wgpu::RenderPipeline>,
    /// By surface shader uid and whether front faces are drawn.
    forward_pipelines: HashMap<(u64, bool), wgpu::RenderPipeline>,
    shadow_pipelines: HashMap<ShadowStencil, wgpu::RenderPipeline>,
    /// The transmittance's and the translucent depth's (`ShadowPart`).
    translucent_shadow_pipelines: [Option<wgpu::RenderPipeline>; 2],
    /// The opaque meshes' draws per group.
    groups: Vec<(GroupKey, Vec<DrawIndexed>)>,
    /// The translucent meshes' draws, back to front.
    translucent: Vec<(GroupKey, DrawIndexed)>,
    /// The casters of each (light scope, clip scope).
    shadows: HashMap<(i32, i32), Vec<DrawIndexed>>,
    translucent_shadows: HashMap<i32, Vec<DrawIndexed>>,
    /// By the frame they see through.
    scene_groups: HashMap<(bool, u64), wgpu::BindGroup>,
    targets: u64,
}

impl GlMeshes {
    pub fn new(gpu: &Gpu) -> Result<GlMeshes> {
        let device = &gpu.device;
        let (scene_layout, material_layout) = create_layouts(device);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });
        let defaults = SLOT_DEFAULT
            .iter()
            .zip(SLOT_IS_SRGB)
            .map(|(rgba, srgb)| upload_texture(gpu, &[(1, 1, rgba.to_vec())], srgb))
            .collect();
        Ok(GlMeshes {
            objects: RecordTexture::new(gpu, "mesh objects"),
            materials: RecordTexture::new(gpu, "materials"),
            vertices: GrowableBuffer::new(device, "mesh vertices", wgpu::BufferUsages::VERTEX),
            indices: GrowableBuffer::new(device, "mesh indices", wgpu::BufferUsages::INDEX),
            shader: gpu.shader("webgl/mesh.wgsl", &[])?,
            scene_layout,
            material_layout,
            sampler,
            defaults,
            textures: HashMap::new(),
            material_groups: HashMap::new(),
            surface_shaders: HashMap::new(),
            gbuffer_pipelines: HashMap::new(),
            forward_pipelines: HashMap::new(),
            shadow_pipelines: HashMap::new(),
            translucent_shadow_pipelines: [None, None],
            groups: Vec::new(),
            translucent: Vec::new(),
            shadows: HashMap::new(),
            translucent_shadows: HashMap::new(),
            scene_groups: HashMap::new(),
            targets: u64::MAX,
        })
    }

    /// Upload the frame's meshes. `targets` changes when the mask layers
    /// are a new texture.
    pub fn prepare(&mut self, gpu: &Gpu, data: &MeshData, targets: u64) -> Result<()> {
        let mut grown = self.objects.write_all(gpu, data.objects);
        grown |= self.materials.write_all(gpu, data.materials);
        self.vertices
            .write_records(&gpu.device, &gpu.queue, &data.vertices);
        self.indices
            .write_records(&gpu.device, &gpu.queue, &data.indices);
        if grown || targets != self.targets {
            self.scene_groups.clear();
            self.targets = targets;
        }

        let mut used_textures = HashSet::new();
        let mut used_shaders = HashSet::new();
        let mut keys = Vec::with_capacity(data.groups.len());
        for group in data.groups {
            let uids: Vec<u64> = group
                .textures
                .iter()
                .map(|t| t.as_ref().map_or(0, |t| t.uid))
                .collect();
            for (texture, srgb) in group.textures.iter().zip(SLOT_IS_SRGB) {
                if let Some(texture) = texture {
                    used_textures.insert((texture.uid, srgb));
                    if let Entry::Vacant(slot) = self.textures.entry((texture.uid, srgb)) {
                        slot.insert(upload_texture(gpu, &mip_levels(texture), srgb));
                    }
                }
            }
            if !self.material_groups.contains_key(&uids) {
                let bind_group = self.create_material_group(gpu, &uids);
                self.material_groups.insert(uids.clone(), bind_group);
            }
            let shader = self.surface_shader(gpu, group.surface_shader.as_deref())?;
            used_shaders.insert(shader);
            keys.push((uids, shader));
        }
        self.groups = keys
            .iter()
            .cloned()
            .zip(data.groups.iter().map(|group| group.draws.clone()))
            .collect();
        self.translucent = data
            .translucent
            .iter()
            .map(|(group, draw)| (keys[*group].clone(), *draw))
            .collect();
        self.shadows = split_by_clip(data.shadow_draws);
        self.translucent_shadows = data
            .translucent_shadow_draws
            .iter()
            .filter(|(_, casters, _)| !casters.is_empty())
            .map(|(scope, casters, _)| (*scope, casters.clone()))
            .collect();
        let used_groups: HashSet<&Vec<u64>> = keys.iter().map(|(uids, _)| uids).collect();
        self.material_groups
            .retain(|key, _| used_groups.contains(key));
        self.textures.retain(|key, _| used_textures.contains(key));
        self.surface_shaders
            .retain(|uid, _| used_shaders.contains(uid));
        self.gbuffer_pipelines
            .retain(|uid, _| *uid == 0 || used_shaders.contains(uid));
        self.forward_pipelines
            .retain(|(uid, _), _| *uid == 0 || used_shaders.contains(uid));
        Ok(())
    }

    pub fn has_translucent(&self) -> bool {
        !self.translucent.is_empty()
    }

    /// Draw the opaque meshes into the G-buffer.
    pub fn draw_gbuffer(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
    ) {
        for ((_, shader), _) in &self.groups {
            if !self.gbuffer_pipelines.contains_key(shader) {
                let module = self.surface_shaders.get(shader).unwrap_or(&self.shader);
                let pipeline = self.create_gbuffer_pipeline(gpu, module);
                self.gbuffer_pipelines.insert(*shader, pipeline);
            }
        }
        self.bind_scene(gpu, pass, frame, mask_layers);
        for ((uids, shader), draws) in &self.groups {
            if draws.is_empty() {
                continue;
            }
            pass.set_pipeline(&self.gbuffer_pipelines[shader]);
            pass.set_bind_group(1, &self.material_groups[uids], &[]);
            self.issue(pass, draws);
        }
    }

    /// Draw the translucent meshes, back to front, each its back faces then
    /// its front faces, lit with `lighting` (mesh.wgsl's group 2).
    pub fn draw_translucent(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
        lighting_layout: &wgpu::BindGroupLayout,
        lighting: &wgpu::BindGroup,
    ) {
        for ((_, shader), _) in &self.translucent {
            for front in [false, true] {
                if !self.forward_pipelines.contains_key(&(*shader, front)) {
                    let module = self.surface_shaders.get(shader).unwrap_or(&self.shader);
                    let pipeline =
                        self.create_forward_pipeline(gpu, module, front, lighting_layout);
                    self.forward_pipelines.insert((*shader, front), pipeline);
                }
            }
        }
        self.bind_scene(gpu, pass, frame, mask_layers);
        pass.set_bind_group(2, lighting, &[]);
        for ((uids, shader), draw) in &self.translucent {
            pass.set_bind_group(1, &self.material_groups[uids], &[]);
            for front in [false, true] {
                pass.set_pipeline(&self.forward_pipelines[&(*shader, front)]);
                self.issue(pass, std::slice::from_ref(draw));
            }
        }
    }

    pub fn shadow_clips(&self, scope: i32) -> Vec<i32> {
        self.shadows
            .keys()
            .filter(|(light, _)| *light == scope)
            .map(|(_, clip)| *clip)
            .collect()
    }

    /// Draw the depth of light scope `scope`'s opaque casters in clip scope
    /// `clip` (`clipped`: where the stencil equals the reference).
    pub fn draw_shadow(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
        (scope, clip, clipped): (i32, i32, bool),
    ) {
        let Some(draws) = self.shadows.get(&(scope, clip)).cloned() else {
            return;
        };
        let stencil = if clipped {
            ShadowStencil::Clipped
        } else {
            ShadowStencil::None
        };
        if !self.shadow_pipelines.contains_key(&stencil) {
            let pipeline = self.create_shadow_pipeline(gpu, stencil);
            self.shadow_pipelines.insert(stencil, pipeline);
        }
        pass.set_pipeline(&self.shadow_pipelines[&stencil]);
        self.bind_scene(gpu, pass, frame, mask_layers);
        self.issue(pass, &draws);
    }

    pub fn has_translucent_shadows(&self, scope: i32) -> bool {
        self.translucent_shadows.contains_key(&scope)
    }

    /// Draw light scope `scope`'s translucent casters into one part of a
    /// shadow layer: its transmittance or its translucent depth. WebGL2
    /// blends every target of a pass alike, and the two blend apart
    /// (multiplied, the nearest kept), so each is a pass of its own.
    pub fn draw_translucent_shadow(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
        scope: i32,
        part: ShadowPart,
    ) {
        let Some(draws) = self.translucent_shadows.get(&scope).cloned() else {
            return;
        };
        if self.translucent_shadow_pipelines[part as usize].is_none() {
            self.translucent_shadow_pipelines[part as usize] = Some(self.create_translucent_shadow_pipeline(gpu, part));
        }
        pass.set_pipeline(self.translucent_shadow_pipelines[part as usize].as_ref().unwrap());
        self.bind_scene(gpu, pass, frame, mask_layers);
        self.issue(pass, &draws);
    }

    /// The shadow frames buffer was made again: its bind groups are stale.
    pub fn forget_shadow_groups(&mut self) {
        self.scene_groups.retain(|(shadow, _), _| !shadow);
    }

    fn bind_scene(
        &mut self,
        gpu: &Gpu,
        pass: &mut wgpu::RenderPass,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
    ) {
        let key = (frame.shadow, frame.offset);
        if !self.scene_groups.contains_key(&key) {
            let group = self.create_scene_group(gpu, frame, mask_layers);
            self.scene_groups.insert(key, group);
        }
        pass.set_bind_group(0, &self.scene_groups[&key], &[]);
        pass.set_index_buffer(self.indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
    }

    /// Issue `draws`, each with the vertex buffer bound from its mesh's
    /// first vertex (the base vertex WebGL2 lacks).
    fn issue(&self, pass: &mut wgpu::RenderPass, draws: &[DrawIndexed]) {
        for draw in draws {
            let start = draw.base_vertex as u64 * VERTEX_SIZE;
            pass.set_vertex_buffer(0, self.vertices.buffer.slice(start..));
            pass.draw_indexed(
                draw.first_index..draw.first_index + draw.index_count,
                0,
                draw.first_instance..draw.first_instance + draw.instance_count,
            );
        }
    }

    fn surface_shader(&mut self, gpu: &Gpu, shader: Option<&SurfaceShader>) -> Result<u64> {
        let Some(shader) = shader else {
            return Ok(0);
        };
        if let Entry::Vacant(slot) = self.surface_shaders.entry(shader.uid) {
            // A SurfaceShader takes the place of the default one, as natively.
            let code = shader.wgsl();
            slot.insert(gpu.checked_shader("webgl/mesh.wgsl", &[(DEFAULT_SURFACE_SHADER, &code)])?);
        }
        Ok(shader.uid)
    }

    fn create_scene_group(
        &self,
        gpu: &Gpu,
        frame: SeenFrom,
        mask_layers: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let view = wgpu::BindingResource::TextureView;
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("webgl mesh scene"),
            layout: &self.scene_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: frame.frames,
                        offset: frame.offset,
                        size: wgpu::BufferSize::new(size_of::<Frame>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: view(&self.objects.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: view(&self.materials.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: view(mask_layers),
                },
            ],
        })
    }

    fn create_material_group(&self, gpu: &Gpu, uids: &[u64]) -> wgpu::BindGroup {
        let mut entries: Vec<wgpu::BindGroupEntry> = uids
            .iter()
            .zip(SLOT_IS_SRGB)
            .enumerate()
            .map(|(slot, (uid, srgb))| wgpu::BindGroupEntry {
                binding: slot as u32,
                resource: wgpu::BindingResource::TextureView(if *uid == 0 {
                    &self.defaults[slot]
                } else {
                    &self.textures[&(*uid, srgb)]
                }),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: SLOT_IS_SRGB.len() as u32,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        });
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("webgl material"),
            layout: &self.material_layout,
            entries: &entries,
        })
    }

    fn pipeline(
        &self,
        gpu: &Gpu,
        module: &wgpu::ShaderModule,
        layouts: &[Option<&wgpu::BindGroupLayout>],
        (entry_point, targets): (&str, &[Option<wgpu::ColorTargetState>]),
        cull_mode: Option<wgpu::Face>,
        depth_stencil: wgpu::DepthStencilState,
    ) -> wgpu::RenderPipeline {
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Float32, 4 => Float32x4
        ];
        gpu.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: VERTEX_SIZE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attributes,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(depth_stencil),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets,
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    fn create_gbuffer_pipeline(
        &self,
        gpu: &Gpu,
        module: &wgpu::ShaderModule,
    ) -> wgpu::RenderPipeline {
        let targets: Vec<Option<wgpu::ColorTargetState>> = GBUFFER_FORMATS
            .iter()
            .map(|format| Some((*format).into()))
            .collect();
        // Double sided: the fragment shader flips back-face normals.
        self.pipeline(
            gpu,
            module,
            &[Some(&self.scene_layout), Some(&self.material_layout)],
            ("fs_main", &targets),
            None,
            depth_test(true, wgpu::CompareFunction::Less, DEPTH_FORMAT),
        )
    }

    fn create_forward_pipeline(
        &self,
        gpu: &Gpu,
        module: &wgpu::ShaderModule,
        front: bool,
        lighting: &wgpu::BindGroupLayout,
    ) -> wgpu::RenderPipeline {
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let target = [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState {
                color: over,
                alpha: over,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        self.pipeline(
            gpu,
            module,
            &[
                Some(&self.scene_layout),
                Some(&self.material_layout),
                Some(lighting),
            ],
            ("fs_forward", &target),
            Some(if front {
                wgpu::Face::Back
            } else {
                wgpu::Face::Front
            }),
            depth_test(true, wgpu::CompareFunction::Less, DEPTH_FORMAT),
        )
    }

    fn create_shadow_pipeline(&self, gpu: &Gpu, stencil: ShadowStencil) -> wgpu::RenderPipeline {
        self.pipeline(
            gpu,
            &self.shader,
            &[Some(&self.scene_layout)],
            ("fs_shadow", &[]),
            None,
            shadow_depth_stencil(stencil),
        )
    }

    fn create_translucent_shadow_pipeline(&self, gpu: &Gpu, part: ShadowPart) -> wgpu::RenderPipeline {
        // Transmittance multiplies (dst * src); depth keeps the nearest.
        let multiply = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::Src,
            operation: wgpu::BlendOperation::Add,
        };
        let nearest = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Min,
        };
        let target = |format, blend: wgpu::BlendComponent| {
            Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState {
                    color: blend,
                    alpha: blend,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        // fs_shadow_translucent writes both; the other target is left out.
        let targets = match part {
            ShadowPart::Transmittance => [target(TRANSMITTANCE_FORMAT, multiply), None],
            ShadowPart::TranslucentDepth => [None, target(TRANSLUCENT_DEPTH_FORMAT, nearest)],
        };
        self.pipeline(
            gpu,
            &self.shader,
            &[Some(&self.scene_layout)],
            ("fs_shadow_translucent", &targets),
            None,
            depth_test(false, wgpu::CompareFunction::LessEqual, SHADOW_FORMAT),
        )
    }
}

fn depth_test(
    write: bool,
    compare: wgpu::CompareFunction,
    format: wgpu::TextureFormat,
) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: Default::default(),
        bias: Default::default(),
    }
}

/// Each light scope's casters by clip scope.
fn split_by_clip(lists: &[ShadowList<DrawIndexed>]) -> HashMap<(i32, i32), Vec<DrawIndexed>> {
    let mut split = HashMap::new();
    for (scope, casters, clips) in lists {
        let mut at = 0usize;
        for &(clip, count) in clips {
            split.insert((*scope, clip), casters[at..at + count as usize].to_vec());
            at += count as usize;
        }
    }
    split
}

fn create_layouts(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::BindGroupLayout) {
    let vertex = wgpu::ShaderStages::VERTEX;
    let fragment = wgpu::ShaderStages::FRAGMENT;
    let scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgl mesh scene"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vertex | fragment,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            record_entry(1, vertex | fragment), // objects
            record_entry(3, fragment),          // materials
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: fragment,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..SLOT_IS_SRGB.len() as u32)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        })
        .collect();
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: SLOT_IS_SRGB.len() as u32,
        visibility: fragment,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    let material = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgl material"),
        entries: &entries,
    });
    (scene, material)
}
