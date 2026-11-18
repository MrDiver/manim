// The deferred lighting pass of the WebGL2 renderer: lights the G-buffer
// once per pixel, with the shared code of deferred_shading.wgsl. WebGL2
// reads no single samples of a multisampled texture, so its G-buffer has
// one sample and the pass is deferred_lighting.wgsl's `fs_light_pixel`
// alone (shaded at the pixel's center). Lights, shadow views and scope
// parents are in record textures (lighting_textures.wgsl); the depth is
// bound as plain floats (GLSL reads no depth texture texel by texel).

#include "frame.wgsl"
#include "fullscreen.wgsl"

@group(0) @binding(1) var lights: texture_2d<u32>;
@group(0) @binding(2) var albedo_occlusion_samples: texture_2d<f32>;
@group(0) @binding(3) var normal_roughness_samples: texture_2d<f32>;
@group(0) @binding(4) var emissive_metallic_samples: texture_2d<f32>;
@group(0) @binding(5) var depth_samples: texture_2d<f32>;
@group(0) @binding(6) var shadow_maps: texture_depth_2d_array;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;
@group(0) @binding(8) var shadow_views: texture_2d<u32>;
@group(0) @binding(9) var scope_samples: texture_2d<f32>;
@group(0) @binding(10) var scope_parents: texture_2d<u32>;
@group(0) @binding(11) var shadow_transmittance: texture_2d_array<f32>;
@group(0) @binding(12) var shadow_translucent_depth: texture_2d_array<f32>;
@group(0) @binding(13) var shadow_map_depths: texture_2d_array<f32>;

@fragment
fn fs_light_pixel(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(floor(position.xy));
    let window = vec2<f32>(pixel) + vec2<f32>(0.5);
    return shade(pixel, window, textureLoad(depth_samples, pixel, 0).r, 0);
}

#include "webgl/lighting_textures.wgsl"
#include "deferred_shading.wgsl"
