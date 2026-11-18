//! The GPU device and shader loading: the shaders compiled into the
//! library (shaders.rs), their `#include "file.wgsl"` lines expanded,
//! each file at most once per shader.

use std::collections::HashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::gpu::shaders;

pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Shadow maps: depth, and a stencil for the masks of clipped casters.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32FloatStencil8;
/// How much light translucent casters let through, per shadow map texel
/// (multiplied together; 1 without any).
pub const TRANSMITTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// The nearest translucent caster per shadow map texel, as a linear depth
/// (`translucent_depth` in mesh.wgsl); half floats blend on every device.
pub const TRANSLUCENT_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// The lighting pass's stencil, which marks the pixels on an edge.
pub const EDGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Stencil8;
/// Linear radiance of lit meshes, before tone mapping.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Color targets of the G-buffer (see gbuffer.wgsl).
pub const GBUFFER_FORMATS: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba8UnormSrgb, // base color, occlusion
    wgpu::TextureFormat::Rgba16Float,    // world normal, roughness
    wgpu::TextureFormat::Rgba16Float,    // emissive radiance, metallic
    wgpu::TextureFormat::R16Float,       // clip scope (selects the lights), -1 for none
];

/// How a shadow pass draw uses the stencil of the shadow map, which holds
/// the masks of clip scopes (`ShadowStencil`, see shadow_pass.rs).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShadowStencil {
    /// An unclipped caster: depth only, the stencil is ignored.
    None,
    /// A clipped caster: only where the stencil equals the reference.
    Clipped,
    /// The outermost mask of a clip scope: writes the reference, no depth.
    Mask,
    /// A nested mask: where the stencil equals the reference, counts it up
    /// by one; no depth.
    InnerMask,
}

/// The depth-stencil state of a shadow pass pipeline (`shadow_depth_stencil`).
pub fn shadow_depth_stencil(stencil: ShadowStencil) -> wgpu::DepthStencilState {
    use wgpu::{CompareFunction as Compare, StencilOperation as Op};
    let (compare, pass_op) = match stencil {
        ShadowStencil::None => (Compare::Always, Op::Keep),
        ShadowStencil::Clipped => (Compare::Equal, Op::Keep),
        ShadowStencil::Mask => (Compare::Always, Op::Replace),
        ShadowStencil::InnerMask => (Compare::Equal, Op::IncrementClamp),
    };
    let face = wgpu::StencilFaceState {
        compare,
        fail_op: Op::Keep,
        depth_fail_op: Op::Keep,
        pass_op,
    };
    let mask = matches!(stencil, ShadowStencil::Mask | ShadowStencil::InnerMask);
    wgpu::DepthStencilState {
        format: SHADOW_FORMAT,
        depth_write_enabled: Some(!mask),
        depth_compare: Some(if mask { Compare::Always } else { Compare::Less }),
        stencil: wgpu::StencilState {
            front: face,
            back: face,
            read_mask: 0xFF,
            write_mask: 0xFF,
        },
        bias: wgpu::DepthBiasState {
            constant: 0,
            slope_scale: if mask { 0.0 } else { 1.5 },
            clamp: 0.0,
        },
    }
}

pub struct Gpu {
    /// What the device was opened on (a canvas asks it what it can show).
    #[cfg_attr(not(feature = "web"), allow(dead_code))]
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub timestamps: bool,
    /// Indirect draws can start past instance 0 (`indirect-first-instance`,
    /// optional in WebGPU). Without it the geometries issue the same draws
    /// directly, from their copies of the records (geometry/mod.rs).
    pub indirect_first_instance: bool,
    /// What this device can do that the draw stage adapts to.
    pub caps: Caps,
}

/// What a device can do that the draw stage adapts to (render/draw/): one
/// draw stage serves WebGPU, Vulkan, Metal and DX12 as well as WebGL2,
/// which lacks storage buffers, single-sample reads of multisampled
/// textures and blending render targets apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    /// Records are kept in textures, not storage buffers (`RecordStore`,
    /// gpu/records.rs), and the WebGL2 shaders read them (shaders/webgl/).
    pub records_in_textures: bool,
    /// Every target of a pass may blend its own way; without it, passes
    /// that blend targets apart draw each target alone.
    pub independent_blend: bool,
    /// Multisampled textures can be read sample by sample (MSAA in the
    /// lighting and vector passes); without it, one sample per pixel.
    pub sample_reads: bool,
    /// Draws can be read from a buffer (indirect draws); without it, every
    /// draw is issued directly from the records kept on the CPU.
    pub indirect_draws: bool,
}

impl Caps {
    /// The usage of a buffer of draw records: indirect where the device
    /// draws from buffers, else a plain one (only its CPU copy is drawn).
    pub fn draw_buffer_usage(&self) -> wgpu::BufferUsages {
        if self.indirect_draws {
            wgpu::BufferUsages::INDIRECT
        } else {
            wgpu::BufferUsages::COPY_DST
        }
    }
}

impl Caps {
    fn of(adapter: &wgpu::Adapter) -> Caps {
        let downlevel = adapter.get_downlevel_capabilities();
        let storage = adapter.limits().max_storage_buffers_per_shader_stage > 0
            && downlevel.flags.contains(wgpu::DownlevelFlags::VERTEX_STORAGE);
        Caps {
            records_in_textures: !storage || adapter.get_info().backend == wgpu::Backend::Gl,
            independent_blend: downlevel.flags.contains(wgpu::DownlevelFlags::INDEPENDENT_BLEND),
            sample_reads: adapter.get_info().backend != wgpu::Backend::Gl,
            indirect_draws: downlevel.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION),
        }
    }
}

/// The process's devices, made on first use, one per kind of GPU asked
/// for (see `Gpu::shared`). Native only: a browser's device is neither
/// `Send` nor `Sync`, and the page opens it itself (`Gpu::open`).
#[cfg(not(target_arch = "wasm32"))]
static SHARED: Mutex<Vec<(wgpu::PowerPreference, Arc<Gpu>)>> = Mutex::new(Vec::new());

/// Opening the device is async at its core (`Gpu::open`): a web page
/// cannot block, so the browser build awaits it; the native build blocks
/// on it with pollster in `shared`, `create` and `checked_shader`.
#[cfg(not(target_arch = "wasm32"))]
impl Gpu {
    /// The device every renderer of this process that asks for this kind
    /// of GPU uses: drivers refuse more than a few devices at once, and
    /// pipelines and textures are cheaper shared. `preference` chooses
    /// the GPU: `HighPerformance` a dedicated one, `LowPower` an
    /// integrated one (when the dedicated one is busy, or to save power);
    /// whichever there is when there is only one.
    pub fn shared(preference: wgpu::PowerPreference) -> Result<Arc<Gpu>> {
        let mut shared = SHARED.lock().expect("not poisoned");
        if let Some((_, gpu)) = shared.iter().find(|(kind, _)| *kind == preference) {
            return Ok(gpu.clone());
        }
        let gpu = Arc::new(Gpu::create(preference)?);
        shared.push((preference, gpu.clone()));
        Ok(gpu)
    }

    /// `open`, blocking until the device is there.
    pub fn create(preference: wgpu::PowerPreference) -> Result<Gpu> {
        pollster::block_on(Gpu::open(preference))
    }

    /// `shader`, with errors in the code (e.g. a user's surface shader)
    /// returned instead of aborting the process.
    pub fn checked_shader(
        &self,
        filename: &str,
        replacements: &[(&str, &str)],
    ) -> Result<wgpu::ShaderModule> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.shader(filename, replacements)?;
        match pollster::block_on(scope.pop()) {
            None => Ok(module),
            Some(error) => Err(Error::Shader(format!("{filename}: {error}"))),
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Gpu {
    /// `shader`. A page cannot wait for the error scope, so errors in the
    /// code go to the device's uncaptured-error handler (the browser
    /// console) instead of being returned.
    pub fn checked_shader(
        &self,
        filename: &str,
        replacements: &[(&str, &str)],
    ) -> Result<wgpu::ShaderModule> {
        self.shader(filename, replacements)
    }
}

impl Gpu {
    /// A device of the GPU `preference` chooses, with
    /// `indirect-first-instance` and timestamp queries when the adapter
    /// has them.
    pub async fn open(preference: wgpu::PowerPreference) -> Result<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Gpu::open_on(&instance, preference, None).await
    }

    /// `open` on `instance`, with an adapter that can present to
    /// `surface` (a page's canvas, made from the same instance).
    pub async fn open_on(
        instance: &wgpu::Instance,
        preference: wgpu::PowerPreference,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Gpu> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: preference,
                compatible_surface: surface,
                ..Default::default()
            })
            .await
            .map_err(|error| Error::Gpu(format!("no GPU adapter: {error}")))?;
        // Shadow maps have a stencil (SHADOW_FORMAT). first_instance in
        // indirect draws selects the per-draw instance records where the
        // adapter has it; elsewhere the draws are issued directly.
        let required = wgpu::Features::DEPTH32FLOAT_STENCIL8;
        if !adapter.features().contains(required) {
            return Err(Error::Gpu("GPU adapter lacks depth32float-stencil8".into()));
        }
        let mut features = required;
        let indirect_first_instance = adapter
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        if indirect_first_instance {
            features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("manimx core"),
                required_features: features,
                required_limits: if adapter.get_info().backend == wgpu::Backend::Gl {
                    webgl2_limits(&adapter.limits())
                } else {
                    needed_limits(&adapter.limits())
                },
                ..Default::default()
            })
            .await
            .map_err(|error| Error::Gpu(format!("no GPU device: {error}")))?;
        let caps = Caps::of(&adapter);
        Ok(Gpu {
            adapter,
            device,
            queue,
            timestamps,
            indirect_first_instance,
            caps,
        })
    }

    /// Compile a shader file after `#include` expansion and the given
    /// plain-text `replacements` (small variants).
    pub fn shader(
        &self,
        filename: &str,
        replacements: &[(&str, &str)],
    ) -> Result<wgpu::ShaderModule> {
        let mut code = self.load_wgsl(filename, &mut HashSet::new())?;
        for (old, new) in replacements {
            code = code.replace(old, new);
        }
        Ok(self.module(filename, &code))
    }

    pub fn module(&self, label: &str, code: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
    }

    /// A file's source with its `#include "file.wgsl"` lines
    /// expanded, each file at most once.
    fn load_wgsl(&self, filename: &str, included: &mut HashSet<String>) -> Result<String> {
        included.insert(filename.to_string());
        self.expand_includes(&shaders::source(filename)?, included)
    }

    /// `expand_includes` for WGSL given as a string.
    pub fn expand_includes(&self, code: &str, included: &mut HashSet<String>) -> Result<String> {
        let mut out = String::with_capacity(code.len());
        for line in code.split_inclusive('\n') {
            let trimmed = line.trim_end();
            let name = trimmed
                .strip_prefix("#include \"")
                .and_then(|rest| rest.strip_suffix('"'));
            match name {
                Some(name) if included.contains(name) => {
                    out.push_str(&format!("// {name} already included\n"))
                }
                Some(name) => {
                    out.push_str(&self.load_wgsl(name, included)?);
                    if line.ends_with('\n') {
                        out.push('\n');
                    }
                }
                None => out.push_str(line),
            }
        }
        Ok(out)
    }
}

/// The limits the device is opened with: WebGPU's defaults, which every
/// adapter has, raised to the adapter's own for what grows with a scene
/// (buffer pages, picture and shadow map sizes). Asking for all of the
/// adapter's limits fails on some drivers and gains nothing.
fn needed_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        max_texture_dimension_2d: adapter.max_texture_dimension_2d,
        max_texture_array_layers: adapter.max_texture_array_layers,
        ..wgpu::Limits::default()
    }
}

/// The limits a WebGL2 device is opened with (the WebGL2 renderer,
/// webgl/): WebGL2's defaults, which every browser has, raised to the
/// adapter's own texture sizes, which grow with the canvas and the shadow
/// maps.
fn webgl2_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_texture_dimension_2d: adapter.max_texture_dimension_2d,
        max_texture_array_layers: adapter.max_texture_array_layers,
        ..wgpu::Limits::downlevel_webgl2_defaults()
    }
}

/// How many layers a 2D array texture of `count` layers of `size` pixels
/// is made with, so that every backend sees an array: WebGL2 (through
/// wgpu's GL backend) makes a texture of one layer a plain 2D texture, and
/// one of a multiple of six square layers a cube map, whichever view is
/// asked for later.
pub fn array_layers(count: u32, size: (u32, u32)) -> u32 {
    let layers = count.max(2);
    if size.0 == size.1 && layers.is_multiple_of(6) {
        layers + 1
    } else {
        layers
    }
}
