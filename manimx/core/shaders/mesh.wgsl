// Mesh passes: the geometry pass writes opaque Shape3D surfaces into the
// G-buffer (fs_main); the translucent pass lights translucent ones and
// blends them over the lit layer (fs_forward).
//
// Like the vector pipeline, all meshes share storage buffers (vertex
// pulling) and are drawn with multi_draw_indexed_indirect; `first_instance`
// selects the object. Draws are grouped by material texture set, since the
// textures live in a separate bind group (group 1), and by surface shader,
// which makes a pipeline of its own.
//
// Deferred shading: this pass only evaluates materials (material.wgsl),
// lets the mesh's surface shader change the result (surface_shader.wgsl)
// and stores the resulting Surface (gbuffer.wgsl). Lighting happens afterwards,
// once per MSAA sample, in deferred_lighting.wgsl, so the number of lights
// does not multiply the cost of overdraw.
//
// Translucent meshes (opacity or alpha below 1) have no place in a G-buffer
// of one surface per sample, so they are shaded forward: after the
// lighting pass, sorted back to front, each surface is lit here with the
// same material, surface shader and lighting code and blended over the
// lit layer (premultiplied), depth-tested against the opaque meshes
// without writing depth. Each is drawn twice, back faces then front
// faces, so a closed mesh's far side is behind its near side.

#include "frame.wgsl"
#include "material.wgsl"
#include "gbuffer.wgsl"
#include "surface_shader.wgsl"
#include "lighting.wgsl"
#include "lighting_storage.wgsl"

// Interleaved as `MESH_VERTEX_SIZE` in core/src/packing/records.rs says (built by core_callbacks.py).
struct MeshVertex {
    position: vec3<f32>,
    u: f32,
    normal: vec3<f32>,
    v: f32,
    tangent: vec4<f32>,         // zero when the mesh has no tangents
};

@group(0) @binding(1) var<storage, read> objects: array<MeshObject>;
@group(0) @binding(2) var<storage, read> vertices: array<MeshVertex>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;
@group(0) @binding(4) var mask_layers: texture_2d_array<f32>;

// Group 2, only for fs_forward: what lighting.wgsl and shadows.wgsl read.
@group(2) @binding(0) var<storage, read> lights: array<Light>;
@group(2) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(2) @binding(2) var shadow_sampler: sampler_comparison;
@group(2) @binding(3) var<storage, read> shadow_views: array<ShadowView>;
@group(2) @binding(4) var<storage, read> scope_parents: array<i32>;
@group(2) @binding(5) var shadow_transmittance: texture_2d_array<f32>;
@group(2) @binding(6) var shadow_translucent_depth: texture_2d_array<f32>;

@vertex
fn vs_main(
    // For indexed draws this already includes the draw's base_vertex.
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) object_index: u32,
) -> VertexOutput {
    let object = objects[object_index];
    let vertex = vertices[vertex_index];
    let world = object.model * vec4<f32>(vertex.position, 1.0);

    var out: VertexOutput;
    out.clip_position = frame.view_projection * world;
    out.world_position = world.xyz;
    out.normal = (object.normal_matrix * vec4<f32>(vertex.normal, 0.0)).xyz;
    out.tangent = vec4<f32>((object.model * vec4<f32>(vertex.tangent.xyz, 0.0)).xyz, vertex.tangent.w);
    out.uv = vec2<f32>(vertex.u, vertex.v);
    out.object = object_index;
    out.local_position = vertex.position;
    return out;
}

// Where mesh_shading.wgsl reads the records: the storage buffers above.

fn object_at(index: u32) -> MeshObject {
    return objects[index];
}

fn material_at(index: u32) -> Material {
    return materials[index];
}

#include "mesh_shading.wgsl"
