// Mesh surfaces: what the native mesh pipeline (mesh.wgsl) and the WebGL2
// one (webgl/mesh.wgsl) share: the vertex output, the G-buffer and
// forward fragments and the shadow fragments. How the passes work is said
// at the top of mesh.wgsl.
//
// The including shader declares the bindings, makes `VertexOutput` in its
// vertex stage and defines where the records are read from (storage
// buffers natively, textures under WebGL2):
//
//   fn object_at(index: u32) -> MeshObject
//   fn material_at(index: u32) -> Material

#include "frame.wgsl"
#include "material.wgsl"
#include "gbuffer.wgsl"
#include "surface_shader.wgsl"
#include "lighting.wgsl"

// Mirrors `MeshObject` in core/src/packing/records.rs.
struct MeshObject {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>, // inverse transpose of the model's 3x3 part
    material: u32,
    clip: i32,                  // layer in `mask_layers`, or -1
    _pad0: u32,
    _pad1: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) object: u32,
    @location(5) local_position: vec3<f32>,
};


@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> GBuffer {
    let object = object_at(in.object);
    // Meshes are opaque, so clipping is a hard cut at half mask coverage.
    if object.clip >= 0 {
        let pixel = vec2<i32>(floor(in.clip_position.xy));
        if textureLoad(mask_layers, pixel, object.clip, 0).a < 0.5 {
            discard;
        }
    }

    var input: SurfaceInput;
    input.position = in.world_position;
    input.local_position = in.local_position;
    input.normal = in.normal;
    input.tangent = in.tangent;
    input.uv = in.uv;
    input.front_facing = front_facing;
    let surface = shade_surface(evaluate_surface(material_at(object.material), input), input);
    return encode_gbuffer(surface, object.clip);
}

/// A translucent mesh, lit: premultiplied radiance and its alpha (the
/// material's opacity times the node's alpha, times a clip mask's).
@fragment
fn fs_forward(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let object = object_at(in.object);
    let pixel = vec2<i32>(floor(in.clip_position.xy));
    var coverage = 1.0;
    if object.clip >= 0 {
        coverage = textureLoad(mask_layers, pixel, object.clip, 0).a;
    }

    var input: SurfaceInput;
    input.position = in.world_position;
    input.local_position = in.local_position;
    input.normal = in.normal;
    input.tangent = in.tangent;
    input.uv = in.uv;
    input.front_facing = front_facing;
    let surface = shade_surface(evaluate_surface(material_at(object.material), input), input);
    shadow_pixel = vec3<u32>(vec2<u32>(pixel), 0u);
    let radiance = light_surface(surface, view_direction(in.world_position), object.clip) * frame.exposure;
    let alpha = clamp(surface.alpha * coverage, 0.0, 1.0);
    return vec4<f32>(radiance * alpha, alpha);
}

/// Unit vector from a world point towards the viewer.
fn view_direction(point: vec3<f32>) -> vec3<f32> {
    if frame.projection[3][3] == 1.0 {  // orthographic
        return normalize((frame.inverse_view * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
    }
    return normalize(frame.camera_position.xyz - point);
}

/// Shadow maps: depth only, seen from a light (frame.view_projection is
/// the light's view). Opaque meshes block light completely.
@fragment
fn fs_shadow() {}

/// What a translucent caster does to light, seen from a light (after the
/// opaque casters, which it is depth-tested against): the share of light
/// it lets through, multiplied into the transmittance, and its distance
/// along the light's view, of which the nearest is kept (shadow.rs).
struct TranslucentShadow {
    @location(0) transmittance: vec4<f32>,
    @location(1) depth: vec4<f32>,
};

@fragment
fn fs_shadow_translucent(in: VertexOutput) -> TranslucentShadow {
    let alpha = clamp(material_at(object_at(in.object).material).base_color.a, 0.0, 1.0);
    let distance = -(frame.view * vec4<f32>(in.world_position, 1.0)).z;
    return TranslucentShadow(vec4<f32>(1.0 - alpha), vec4<f32>(distance));
}
