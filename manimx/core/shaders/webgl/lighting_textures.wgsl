// Where lighting.wgsl and shadows.wgsl read their records in the WebGL2
// renderer: the record textures `lights`, `shadow_views` and
// `scope_parents` (records.wgsl), declared by the including shader. The
// native renderer reads storage buffers instead (lighting_storage.wgsl).
//
// Layouts as `Light` and `ShadowView` in core/src/render/packet/records.rs;
// the scope parents are i32s, four to a texel. GLSL reads no depth
// texture texel by texel: the shadow maps are bound a second time as
// plain floats, `shadow_map_depths`, sampled with `depth_sampler`
// (records.wgsl: depths under WebGL2).

#include "webgl/records.wgsl"

fn light_at(index: u32) -> Light {
    let first = index * 4u;
    let a = textureLoad(lights, record_texel(first), 0);
    let b = textureLoad(lights, record_texel(first + 1u), 0);
    let c = textureLoad(lights, record_texel(first + 2u), 0);
    let d = textureLoad(lights, record_texel(first + 3u), 0);
    var light: Light;
    light.position = bitcast<vec3<f32>>(a.xyz);
    light.kind = a.w;
    light.direction = bitcast<vec3<f32>>(b.xyz);
    light.range = bitcast<f32>(b.w);
    light.color = bitcast<vec3<f32>>(c.xyz);
    light.inner_cone_cos = bitcast<f32>(c.w);
    light.outer_cone_cos = bitcast<f32>(d.x);
    light.shadow_view = bitcast<i32>(d.y);
    light.size = bitcast<f32>(d.z);
    light.scope = bitcast<i32>(d.w);
    return light;
}

fn scope_parent(scope: i32) -> i32 {
    let texel = textureLoad(scope_parents, record_texel(u32(scope) / 4u), 0);
    return bitcast<i32>(texel[u32(scope) % 4u]);
}

fn shadow_view_at(layer: i32) -> ShadowView {
    let first = u32(layer) * 5u;
    var view: ShadowView;
    view.view_projection = mat4x4<f32>(
        bitcast<vec4<f32>>(textureLoad(shadow_views, record_texel(first), 0)),
        bitcast<vec4<f32>>(textureLoad(shadow_views, record_texel(first + 1u), 0)),
        bitcast<vec4<f32>>(textureLoad(shadow_views, record_texel(first + 2u), 0)),
        bitcast<vec4<f32>>(textureLoad(shadow_views, record_texel(first + 3u), 0)),
    );
    view.params = bitcast<vec4<f32>>(textureLoad(shadow_views, record_texel(first + 4u), 0));
    return view;
}

fn shadow_depth_at(texel: vec2<i32>, layer: i32) -> f32 {
    let size = textureDimensions(shadow_map_depths);
    return textureSampleLevel(shadow_map_depths, depth_sampler, texel_center(texel, size), layer, 0.0).r;
}
