//! Where the draw stage keeps its record lists on the GPU (`RecordStore`):
//! a storage buffer, or under WebGL2, which has no storage buffers, an
//! RGBA32Uint texture (`Caps::records_in_textures`). The draw stage writes
//! and binds every list through `RecordStore`; the shaders read the
//! records through their `*_at` functions, from storage natively and from
//! texels under WebGL2 (shaders/webgl/).
//!
//! In a texture, a record of `n` × 16 bytes takes `n` texels; texel `i`
//! sits at `(i % RECORD_ROW, i / RECORD_ROW)`, as shaders/webgl/records.wgsl
//! reads it. Only the rows a frame's changed records fall in are uploaded
//! again.

use crate::gpu::buffer::{GrowableBuffer, Records};
use crate::gpu::device::Gpu;

/// A record list on the GPU, in a storage buffer or a record texture.
pub enum RecordStore {
    Buffer(GrowableBuffer),
    Texture(RecordTexture),
}

impl RecordStore {
    /// A list for `gpu`, growing without limit.
    pub fn new(gpu: &Gpu, label: &'static str) -> RecordStore {
        RecordStore::with_limit(gpu, label, u64::MAX)
    }

    /// A list whose buffer grows by doubling up to `limit` bytes (a page
    /// of vector records: the largest storage binding).
    pub fn with_limit(gpu: &Gpu, label: &'static str, limit: u64) -> RecordStore {
        if gpu.caps.records_in_textures {
            RecordStore::Texture(RecordTexture::new(gpu, label))
        } else {
            RecordStore::Buffer(GrowableBuffer::with_limit(&gpu.device, label, wgpu::BufferUsages::STORAGE, limit))
        }
    }

    /// Hold `records` (the ranges written since the last frame, or all);
    /// returns whether it was made again (its bind groups are stale).
    pub fn write(&mut self, gpu: &Gpu, records: &Records) -> bool {
        match self {
            RecordStore::Buffer(buffer) => buffer.write_records(&gpu.device, &gpu.queue, records),
            RecordStore::Texture(texture) => texture.write(gpu, records),
        }
    }

    /// Hold `bytes` whole; returns whether it was made again.
    pub fn write_all(&mut self, gpu: &Gpu, bytes: &[u8]) -> bool {
        match self {
            RecordStore::Buffer(buffer) => buffer.upload(&gpu.device, &gpu.queue, bytes),
            RecordStore::Texture(texture) => texture.write_all(gpu, bytes),
        }
    }

    pub fn resource(&self) -> wgpu::BindingResource<'_> {
        match self {
            RecordStore::Buffer(buffer) => buffer.binding(),
            RecordStore::Texture(texture) => wgpu::BindingResource::TextureView(&texture.view),
        }
    }

    /// The layout entry a record list of `gpu` is bound with.
    pub fn entry(gpu: &Gpu, binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
        if gpu.caps.records_in_textures {
            record_entry(binding, visibility)
        } else {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        }
    }
}

/// Texels per row (`RECORD_ROW` in records.wgsl).
pub const RECORD_ROW: u32 = 2048;
/// Bytes per texel.
const TEXEL: usize = 16;
/// Bytes per row.
const ROW_BYTES: usize = RECORD_ROW as usize * TEXEL;

pub struct RecordTexture {
    label: &'static str,
    texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl RecordTexture {
    pub fn new(gpu: &Gpu, label: &'static str) -> RecordTexture {
        let (texture, view) = create(gpu, label, 1);
        RecordTexture {
            label,
            texture,
            view,
        }
    }

    /// Hold `records`: the rows of the records written since the last
    /// frame, or all when the texture is too small or `records` says so.
    /// Returns whether the texture was made again (bind groups referring
    /// to it must be made again too).
    pub fn write(&mut self, gpu: &Gpu, records: &Records) -> bool {
        let rows = rows_for(records.bytes.len());
        let grown = rows > self.texture.height();
        if grown {
            // Grow by doubling, so a growing scene seldom makes it again.
            (self.texture, self.view) =
                create(gpu, self.label, rows.max(2 * self.texture.height()));
        }
        match (&records.written, grown) {
            (Some(ranges), false) => {
                for &(start, stop) in ranges {
                    if stop > start {
                        let first = start * records.record_size / ROW_BYTES;
                        let last = (stop * records.record_size).div_ceil(ROW_BYTES);
                        self.upload_rows(gpu, records.bytes, first, last);
                    }
                }
            }
            _ => self.upload_rows(gpu, records.bytes, 0, rows as usize),
        }
        grown
    }

    /// Hold `bytes` whole (small lists written every frame: lights,
    /// shadow views, scope parents). Returns whether it was made again.
    pub fn write_all(&mut self, gpu: &Gpu, bytes: &[u8]) -> bool {
        let records = Records {
            bytes,
            record_size: TEXEL,
            written: None,
        };
        self.write(gpu, &records)
    }

    /// Upload rows `first..last` of `bytes`, the last one padded.
    fn upload_rows(&self, gpu: &Gpu, bytes: &[u8], first: usize, last: usize) {
        let start = first * ROW_BYTES;
        if start >= bytes.len() || last <= first {
            return;
        }
        let end = (last * ROW_BYTES).min(bytes.len());
        let rows = (end - start).div_ceil(ROW_BYTES);
        let mut data = bytes[start..end].to_vec();
        data.resize(rows * ROW_BYTES, 0);
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: first as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ROW_BYTES as u32),
                rows_per_image: Some(rows as u32),
            },
            wgpu::Extent3d {
                width: RECORD_ROW,
                height: rows as u32,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// Rows that hold `bytes` (at least one).
fn rows_for(bytes: usize) -> u32 {
    (bytes.div_ceil(ROW_BYTES) as u32).max(1)
}

fn create(gpu: &Gpu, label: &'static str, rows: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: RECORD_ROW,
            height: rows,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// A bind group layout entry of a record texture.
pub fn record_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A bind group layout entry of a texture read texel by texel as plain
/// floats: a depth texture under WebGL2, image regions.
pub fn float_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// The sampler depths are read with under WebGL2: nearest, so a 32-bit
/// float depth texture is complete (shaders/webgl/records.wgsl: depths
/// under WebGL2).
pub fn depth_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("depths"),
        ..Default::default()
    })
}

/// A bind group layout entry of `depth_sampler`.
pub fn depth_sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        count: None,
    }
}
