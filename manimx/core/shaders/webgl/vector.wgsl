// The vector pipeline of the WebGL2 renderer: fills and strokes of every
// Shape2D, as vector.wgsl draws them natively, with the shared code of
// vector_shapes.wgsl. What differs under WebGL2:
//
// - The records are in textures (records.wgsl), read by the functions at
//   the end.
// - One sample per pixel, no sample index; the meshes' depth is bound as
//   plain floats and sampled (records.wgsl: depths under WebGL2).
// - `1 / w` is interpolated with perspective (ES 3.0 has no
//   noperspective), which only makes the layer bias a little coarser
//   under a perspective camera (see layer_slope).

#include "frame.wgsl"
#include "color.wgsl"
#include "webgl/records.wgsl"

@group(0) @binding(1) var objects: texture_2d<u32>;
@group(0) @binding(2) var instances: texture_2d<u32>;
@group(0) @binding(3) var fill_vertices: texture_2d<u32>;
@group(0) @binding(4) var fill_colors: texture_2d<u32>;
@group(0) @binding(5) var stroke_points: texture_2d<u32>;
@group(0) @binding(6) var stroke_curves: texture_2d<u32>;
@group(0) @binding(7) var mask_layers: texture_2d_array<f32>;
@group(0) @binding(8) var mesh_depth: texture_2d<f32>;
@group(0) @binding(9) var camera_views: texture_2d_array<f32>;
@group(0) @binding(10) var camera_view_sampler: sampler;
@group(0) @binding(11) var images: texture_2d_array<f32>;
@group(0) @binding(12) var image_sampler: sampler;
// Per image layer: the center of the image's region (uv) and its size. A
// uniform array: a WebGL2 texture array has at most 256 layers.
const MAX_IMAGES: u32 = 256u;
@group(0) @binding(13) var<uniform> image_regions: array<vec4<f32>, MAX_IMAGES>;
@group(0) @binding(14) var depth_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(3) @interpolate(flat) layer: f32,
    @location(4) @interpolate(flat) clip: i32,
    @location(5) inverse_w: f32,
    @location(6) @interpolate(flat) view: i32,
    @location(7) picture: vec2<f32>,
};

/// Vector layer passes: premultiplied color plus the layered depth (as
/// vector.wgsl's fs_main).
@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    let slope = fwidth(in.clip_position.z);
    let fine_slope = layer_slope(in);
    let gradients = picture_gradients(in);
    if hidden_by_meshes(in.clip_position, slope) {
        discard;
    }
    var out: FragmentOutput;
    out.color = premultiplied(shade(in, gradients));
    out.depth = layered_depth(in.clip_position.z, in.layer, fine_slope);
    return out;
}

fn hidden_by_meshes(position: vec4<f32>, slope: f32) -> bool {
    let texel = vec2<i32>(floor(position.xy));
    let mesh = textureSampleLevel(mesh_depth, depth_sampler, texel_center(texel, textureDimensions(mesh_depth)), 0.0).r;
    return position.z > mesh + MESH_DEPTH_TOLERANCE * slope + 1e-7;
}

// Where vector_shapes.wgsl reads the records: the textures above, laid
// out as the records in core/src/render/packet/records.rs.

fn instance_at(index: u32) -> Instance {
    let a = textureLoad(instances, record_texel(index), 0);
    return Instance(a.x, a.y, a.z, a.w);
}

fn object_at(index: u32) -> Object {
    let first = index * 6u;
    let e = textureLoad(objects, record_texel(first + 4u), 0);
    let f = textureLoad(objects, record_texel(first + 5u), 0);
    var object: Object;
    object.model = mat4x4<f32>(
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 1u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 2u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 3u), 0)),
    );
    object.layer = bitcast<f32>(e.x);
    object.clip = bitcast<i32>(e.y);
    object.flags = e.z;
    object.fill_colors = e.w;
    object.alpha = bitcast<f32>(f.x);
    object.view = bitcast<i32>(f.y);
    object.view_scale = bitcast<vec2<f32>>(f.zw);
    return object;
}

fn fill_vertex_at(index: u32) -> FillVertex {
    let a = textureLoad(fill_vertices, record_texel(index), 0);
    return FillVertex(bitcast<vec2<f32>>(a.xy), a.z, bitcast<f32>(a.w));
}

fn fill_color_at(index: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(textureLoad(fill_colors, record_texel(index), 0));
}

fn stroke_point_at(index: u32) -> StrokePoint {
    let a = textureLoad(stroke_points, record_texel(index * 2u), 0);
    let b = textureLoad(stroke_points, record_texel(index * 2u + 1u), 0);
    return StrokePoint(bitcast<vec3<f32>>(a.xyz), bitcast<f32>(a.w), bitcast<vec4<f32>>(b));
}

fn stroke_curve_at(index: u32) -> StrokeCurve {
    let a = textureLoad(stroke_curves, record_texel(index * 2u), 0);
    let b = textureLoad(stroke_curves, record_texel(index * 2u + 1u), 0);
    return StrokeCurve(a.x, bitcast<i32>(a.y), bitcast<i32>(a.z), a.w, b.x, b.y, b.z, b.w);
}

fn image_region_at(layer: i32) -> vec4<f32> {
    return image_regions[layer];
}

#include "vector_shapes.wgsl"
