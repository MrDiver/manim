// Records in textures: WebGL2 has no storage buffers, so the WebGL2
// renderer (core/src/webgl/) keeps each record list in an RGBA32Uint
// texture, `RECORD_ROW` texels a row, a record taking as many texels as it
// has 16-byte parts (core/src/webgl/records.rs). A record's fields are
// read back from the texels' bits.

const RECORD_ROW: u32 = 2048u;

/// Where texel `index` of a record texture is.
fn record_texel(index: u32) -> vec2<i32> {
    return vec2<i32>(i32(index % RECORD_ROW), i32(index / RECORD_ROW));
}


// Depths under WebGL2: a depth texture is read texel by texel as plain
// floats, but WebGL2 counts 32-bit float depth as not filterable, and wgpu
// leaves a depth texture's own filter linear: read alone (textureLoad) the
// texture is incomplete and every depth reads 0. Sampled at the texel's
// center with a nearest sampler (`depth_sampler`) it is complete.

/// Where texel `texel` of a texture of `size` texels is sampled.
fn texel_center(texel: vec2<i32>, size: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(texel) + 0.5) / vec2<f32>(size);
}
