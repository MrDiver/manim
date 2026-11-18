// Vector pipeline: fills and strokes of every Shape2D in the scene.
//
// All geometry lives in a few large storage buffers that are shared by every
// object ("vertex pulling"). The CPU encodes one indirect draw per fill and
// per stroke, and the whole opaque or transparent pass is a single
// multi_draw_indirect call. Each draw's `first_instance` points into the
// `instances` table, which tells this shader what to generate:
//
//   fill   draw: instance_count = 1, vertex_index walks the object's
//                pre-tessellated triangles in `fill_vertices`.
//   stroke draw: instance_count = number of curves, one instance per cubic
//                curve; vertex_index enumerates procedurally generated
//                ribbon / joint / cap triangles (see `stroke_vertex`).
//
// Depth ordering of flat 2D shapes: every object gets a `layer` from its
// painter's order. The fragment shader pulls the depth slightly towards the
// camera per layer, so later objects win the depth test against earlier,
// coplanar ones. This reproduces Manim's painter's order while keeping real
// 3D depth (see `layered_depth`).
//
// That bias only orders vector shapes among themselves: they have their own
// depth buffer. Occlusion by meshes is a separate, unbiased test against the
// G-buffer depth (`hidden_by_meshes`). Otherwise a late shape with a large
// layer could be pulled in front of a mesh surface it is behind.
//
// Clipping: each ClippingGroup's mask is first rendered with this same
// shader (entry point `fs_mask`) into one layer of `mask_layers`. Content
// inside the group reads its layer at its own pixel and multiplies its
// alpha by the mask's alpha. Masks of nested groups are themselves clipped
// by the enclosing mask, so one lookup covers all enclosing groups.
//
// Camera views: the fill of a CameraView shape is the picture of another
// camera, rendered before the frame into one layer of `camera_views`
// (linear, premultiplied, see composite.wgsl). The fill color tints it.
//
// Images: a fill may show an image (Shape2D.fill_image), one layer of
// `images` (sRGB values premultiplied by alpha, with mip levels). Images of
// different sizes share the layer size: each sits in the top left corner of
// its layer, its edge pixels repeated into the rest (so lower mip levels do
// not bleed), and `image_regions` says where. `Object.view` tells them
// apart: camera view layers are 0 and up, NO_VIEW is -1, image layer i is
// -2 - i.

// ---------------------------------------------------------------------------
// Bindings (layouts mirror the record structs in core/src/packing/records.rs)
// ---------------------------------------------------------------------------

#include "frame.wgsl"
#include "color.wgsl"

@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> fill_vertices: array<FillVertex>;
@group(0) @binding(4) var<storage, read> fill_colors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> stroke_points: array<StrokePoint>;
@group(0) @binding(6) var<storage, read> stroke_curves: array<StrokeCurve>;
@group(0) @binding(7) var mask_layers: texture_2d_array<f32>;
@group(0) @binding(8) var mesh_depth: texture_depth_multisampled_2d;
@group(0) @binding(9) var camera_views: texture_2d_array<f32>;
@group(0) @binding(10) var camera_view_sampler: sampler;
@group(0) @binding(11) var images: texture_2d_array<f32>;
@group(0) @binding(12) var image_sampler: sampler;
// Per image layer: the center of the image's region (uv) and its size.
@group(0) @binding(13) var<storage, read> image_regions: array<vec4<f32>>;

// ---------------------------------------------------------------------------
// Shared vertex output
// ---------------------------------------------------------------------------

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(3) @interpolate(flat) layer: f32,
    @location(4) @interpolate(flat) clip: i32,
    // 1 / clip w, linear in screen space: see layer_slope().
    @location(5) @interpolate(linear) inverse_w: f32,
    // Camera views: the layer (NO_VIEW for everything else) and where in
    // the picture this fragment is.
    @location(6) @interpolate(flat) view: i32,
    @location(7) picture: vec2<f32>,
};

/// Vector layer passes: premultiplied color plus the layered depth.
///
/// The vector layer starts out transparent and is composited over the lit
/// 3D layer later, so colors are premultiplied by alpha: that makes MSAA
/// resolve and "over" blending exact for partially covered pixels.
@fragment
fn fs_main(in: VertexOutput, @builtin(sample_index) sample: u32) -> FragmentOutput {
    // Derivatives must be taken before any fragment may be discarded.
    // The mesh test compares against a stored depth, which is as coarse as
    // `fwidth(z)`; the layer bias needs the finer slope (see layer_slope).
    let slope = fwidth(in.clip_position.z);
    let fine_slope = layer_slope(in);
    let gradients = picture_gradients(in);
    if hidden_by_meshes(in.clip_position, sample, slope) {
        discard;
    }
    var out: FragmentOutput;
    out.color = premultiplied(shade(in, gradients));
    out.depth = layered_depth(in.clip_position.z, in.layer, fine_slope);
    return out;
}

fn hidden_by_meshes(position: vec4<f32>, sample: u32, slope: f32) -> bool {
    let mesh = textureLoad(mesh_depth, vec2<i32>(floor(position.xy)), i32(sample));
    return position.z > mesh + MESH_DEPTH_TOLERANCE * slope + 1e-7;
}

// Where vector_shapes.wgsl reads the records: the storage buffers above.

fn instance_at(index: u32) -> Instance {
    return instances[index];
}

fn object_at(index: u32) -> Object {
    return objects[index];
}

fn fill_vertex_at(index: u32) -> FillVertex {
    return fill_vertices[index];
}

fn fill_color_at(index: u32) -> vec4<f32> {
    return fill_colors[index];
}

fn stroke_point_at(index: u32) -> StrokePoint {
    return stroke_points[index];
}

fn stroke_curve_at(index: u32) -> StrokeCurve {
    return stroke_curves[index];
}

fn image_region_at(layer: i32) -> vec4<f32> {
    return image_regions[layer];
}

#include "vector_shapes.wgsl"
