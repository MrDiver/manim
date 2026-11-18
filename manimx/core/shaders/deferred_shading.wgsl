// Deferred shading: lighting one G-buffer sample, what the native lighting
// pass (deferred_lighting.wgsl) and the WebGL2 one
// (webgl/deferred_lighting.wgsl) share. How the pass works is said at the
// top of deferred_lighting.wgsl.
//
// The including shader declares the G-buffer textures
// (`albedo_occlusion_samples`, `normal_roughness_samples`,
// `emissive_metallic_samples`, `scope_samples`; multisampled natively, one
// sample under WebGL2, where `sample` is then the mip level 0) and what
// lighting.wgsl needs.

#include "frame.wgsl"
#include "gbuffer.wgsl"
#include "lighting.wgsl"


/// Radiance and coverage of G-buffer sample `sample` of `pixel`, seen at
/// window position `window` with `depth`.
fn shade(pixel: vec2<i32>, window: vec2<f32>, depth: f32, sample: i32) -> vec4<f32> {
    if depth >= 1.0 {
        return vec4<f32>(0.0);  // no mesh here: transparent
    }
    shadow_pixel = vec3<u32>(vec2<u32>(pixel), u32(sample));  // each sample its own noise
    let world = world_position(window, depth);
    let surface = decode_gbuffer(
        textureLoad(albedo_occlusion_samples, pixel, sample),
        textureLoad(normal_roughness_samples, pixel, sample),
        textureLoad(emissive_metallic_samples, pixel, sample),
        world,
    );
    let scope = i32(round(textureLoad(scope_samples, pixel, sample).r));
    let radiance = light_surface(surface, view_direction(world), scope) * frame.exposure;
    return vec4<f32>(radiance, 1.0);
}


/// World position of a fragment from its window coordinates and depth.
fn world_position(window: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(window.x * frame.viewport.z * 2.0 - 1.0, 1.0 - window.y * frame.viewport.w * 2.0);
    let view = frame.inverse_projection * vec4<f32>(ndc, depth, 1.0);
    return (frame.inverse_view * vec4<f32>(view.xyz / view.w, 1.0)).xyz;
}

/// Unit vector from a world point towards the viewer.
fn view_direction(point: vec3<f32>) -> vec3<f32> {
    if frame.projection[3][3] == 1.0 {  // orthographic
        return normalize((frame.inverse_view * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
    }
    return normalize(frame.camera_position.xyz - point);
}
