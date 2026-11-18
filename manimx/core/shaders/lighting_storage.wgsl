// Where lighting.wgsl and shadows.wgsl read their records in the native
// renderer: the storage buffers `lights`, `scope_parents` and
// `shadow_views`, declared by the including shader (deferred_lighting.wgsl,
// mesh.wgsl). The WebGL2 renderer reads them from textures instead
// (webgl/lighting_textures.wgsl).

fn light_at(index: u32) -> Light {
    return lights[index];
}

fn scope_parent(scope: i32) -> i32 {
    return scope_parents[scope];
}

fn shadow_view_at(layer: i32) -> ShadowView {
    return shadow_views[layer];
}

fn shadow_depth_at(texel: vec2<i32>, layer: i32) -> f32 {
    return textureLoad(shadow_maps, texel, layer, 0);
}
