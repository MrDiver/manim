# 01: A WebGL2 preview renderer for browsers without WebGPU

**Status:** needs-triage (prototype answered the question; build waits for the user's go)

**Why:** Chromium on Linux offers WebGPU only with Vulkan on (a flag), so
the playground shows no frame there. A fourth renderer behind the
world-Updates seam (ADR-0003, layer 5) draws a preview on WebGL2, which
every browser has; the native and WebGPU renderers stay untouched.

## What the prototype showed (2026-11-18)

Branch `prototype/webgl-preview`, commit bcdcee58 (throwaway; its message
has the details).

- wgpu's WebGL2 backend works in Chromium 151 on Linux without flags.
- The `Packer` is reused unchanged: `Packet` + `Uploads` is the seam.
- `vector.wgsl` is reused through plain-text replacements: the six
  record pages become RGBA32Uint textures read by `load_*` functions;
  first instance from a uniform (WebGL2 has no base instance); no mesh
  depth, no `sample_index`, no `@interpolate(linear)`.
- The example project's 2D scenes, Typst text and strokes draw right,
  while playing. About 500 lines of Rust, 30 of JS.

## Open for the real build

- Meshes (mesh.wgsl through the same replacements, simple lighting),
  clipping masks, images; decide what stays out (shadows, effects).
- Upload only written record ranges, not whole pages per frame.
- Thumbnails: one shared WebGL context instead of one per scene.
- A reference image test against the native renderer.
- The status bar names the preview; the page's notice only without WebGL2.

## Plan for the full renderer (2026-11-18, the user's go: everything, no string replacement)

A new renderer for WebGL2 beside the native one. What runs under WebGL2
is used directly; what does not is written new for it.

Used directly:
- Rust: the Packer (`Packet` + `Uploads`), targets.rs (one sample),
  images.rs, textures.rs, the Compositor with every effect, fullscreen.rs,
  the wire and its decoder.
- Shaders: frame, color, surface, material, gbuffer, surface_shader,
  lighting, shadows, fullscreen, composite, bloom, depth of field, lens,
  finalize.

Written new (core/src/webgl/, core/shaders/webgl/):
- Records in textures instead of storage buffers (vector pages, mesh
  objects and materials, lights, shadow views, scope parents); mesh
  vertices as a real vertex buffer.
- Vector geometry, mesh geometry, deferred lighting (one sample per
  pixel, no sample_index), the shadow and other passes, the drawer.
- The page's front end; thumbnails on one shared WebGL context.

Seams in the native code (no behaviour change, checked by its reference
image tests):
1. Shared shader code reads records through functions (`light_at`,
   `scope_parent`, `shadow_view_at`, `object_at`, ...) that each
   renderer's own shader defines; the vector and mesh shaders move their
   shared part into includes (`vector_shapes.wgsl`, `mesh_shading.wgsl`,
   `deferred_shading.wgsl`).
2. `RenderPipeline` is generic over the renderer that makes its layers
   (a trait `LayerRenderer`), so the WebGL2 renderer reuses the whole
   compositing (effects, tone map, sub-frames, views).

Order, each step committed: 1 shader seams; 2 RenderPipeline seam;
3 vectors (masks, images, camera views) with compositing; 4 meshes,
G-buffer, lighting, translucent meshes; 5 shadows (PCF, PCSS,
translucent); 6 thumbnails; 7 reference image test against native.
