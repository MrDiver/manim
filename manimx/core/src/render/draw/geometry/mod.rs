//! What the passes draw: per kind of render object its GPU buffers,
//! pipelines and bind groups, and how it draws in each role (color, mask,
//! shadow, G-buffer). `VectorGeometry` (vectors.rs) draws `RShape2D` and
//! `RCurve3D` with the images and camera view pictures their fills show
//! (the pictures are made by the compositor and handed in); `MeshGeometry`
//! (meshes.rs) draws `RShape3D` and `RParticles` with their material
//! textures.

pub mod images;
pub mod meshes;
pub mod textures;
pub mod vectors;

use crate::gpu::device::Gpu;
use crate::render::packet::records::{DrawIndexed, DrawIndirect};

/// Draw records `first..first + count` of `buffer`, whose copy on the CPU
/// is `records`: in one multi-draw where the device selects instances in
/// indirect draws (`Gpu::indirect_first_instance`), else one direct draw
/// per record (a direct draw may always start past instance 0).
pub fn draw_many(
    gpu: &Gpu,
    pass: &mut wgpu::RenderPass,
    buffer: &wgpu::Buffer,
    records: &[DrawIndirect],
    first: u64,
    count: u32,
) {
    if gpu.indirect_first_instance && gpu.caps.indirect_draws {
        let size = size_of::<DrawIndirect>() as u64;
        pass.multi_draw_indirect(buffer, first * size, count);
        return;
    }
    for draw in &records[first as usize..first as usize + count as usize] {
        pass.draw(
            draw.first_vertex..draw.first_vertex + draw.vertex_count,
            draw.first_instance..draw.first_instance + draw.instance_count,
        );
    }
}

/// `draw_many` for indexed draws.
pub fn draw_many_indexed(
    gpu: &Gpu,
    pass: &mut wgpu::RenderPass,
    buffer: &wgpu::Buffer,
    records: &[DrawIndexed],
    first: u64,
    count: u32,
) {
    if gpu.indirect_first_instance && gpu.caps.indirect_draws {
        let size = size_of::<DrawIndexed>() as u64;
        pass.multi_draw_indexed_indirect(buffer, first * size, count);
        return;
    }
    for draw in &records[first as usize..first as usize + count as usize] {
        pass.draw_indexed(
            draw.first_index..draw.first_index + draw.index_count,
            draw.base_vertex,
            draw.first_instance..draw.first_instance + draw.instance_count,
        );
    }
}
