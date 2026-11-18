// The mesh passes of the WebGL2 renderer, as mesh.wgsl draws them natively,
// with the shared code of mesh_shading.wgsl. What differs under WebGL2:
//
// - The vertices come from a vertex buffer (attributes as `MeshVertex` in
//   core/src/render/packet/records.rs lays them out) instead of being
//   pulled from storage; the index buffer is the same.
// - Objects, materials, lights, shadow views and scope parents are in
//   record textures (records.wgsl), read by the functions below and in
//   lighting_textures.wgsl.
// - `first_instance` still selects the object: wgpu emulates it on WebGL2.

#include "frame.wgsl"
#include "webgl/records.wgsl"

@group(0) @binding(1) var objects: texture_2d<u32>;
@group(0) @binding(3) var materials: texture_2d<u32>;
@group(0) @binding(4) var mask_layers: texture_2d_array<f32>;

// Group 2, only for fs_forward: what lighting.wgsl and shadows.wgsl read.
@group(2) @binding(0) var lights: texture_2d<u32>;
@group(2) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(2) @binding(2) var shadow_sampler: sampler_comparison;
@group(2) @binding(3) var shadow_views: texture_2d<u32>;
@group(2) @binding(4) var scope_parents: texture_2d<u32>;
@group(2) @binding(5) var shadow_transmittance: texture_2d_array<f32>;
@group(2) @binding(6) var shadow_translucent_depth: texture_2d_array<f32>;
@group(2) @binding(7) var shadow_map_depths: texture_2d_array<f32>;
@group(2) @binding(8) var depth_sampler: sampler;

struct MeshVertex {
    @location(0) position: vec3<f32>,
    @location(1) u: f32,
    @location(2) normal: vec3<f32>,
    @location(3) v: f32,
    @location(4) tangent: vec4<f32>,    // zero when the mesh has no tangents
};

@vertex
fn vs_main(vertex: MeshVertex, @builtin(instance_index) object_index: u32) -> VertexOutput {
    let object = object_at(object_index);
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

// Where mesh_shading.wgsl reads the records: the textures above.

fn object_at(index: u32) -> MeshObject {
    let first = index * 9u;
    let e = textureLoad(objects, record_texel(first + 8u), 0);
    var object: MeshObject;
    object.model = mat4x4<f32>(
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 1u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 2u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 3u), 0)),
    );
    object.normal_matrix = mat4x4<f32>(
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 4u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 5u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 6u), 0)),
        bitcast<vec4<f32>>(textureLoad(objects, record_texel(first + 7u), 0)),
    );
    object.material = e.x;
    object.clip = bitcast<i32>(e.y);
    return object;
}

fn material_at(index: u32) -> Material {
    let first = index * 3u;
    let c = bitcast<vec4<f32>>(textureLoad(materials, record_texel(first + 2u), 0));
    var material: Material;
    material.base_color = bitcast<vec4<f32>>(textureLoad(materials, record_texel(first), 0));
    material.emissive = bitcast<vec4<f32>>(textureLoad(materials, record_texel(first + 1u), 0));
    material.metallic = c.x;
    material.roughness = c.y;
    material.normal_scale = c.z;
    material.occlusion_strength = c.w;
    return material;
}

#include "webgl/lighting_textures.wgsl"
#include "mesh_shading.wgsl"
