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
