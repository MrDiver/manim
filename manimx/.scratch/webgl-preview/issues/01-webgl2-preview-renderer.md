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

## Progress (2026-11-18)

Built, steps 1 to 7: f470955b (shader seams), 875fe2e3 (RenderPipeline
seam), 2987f19f (WebGL2 shaders and their check), 9580298d (the
renderer, the page's choice, the tests), a3633f5a (thumbnail renderers
capped under WebGL2). Everything native draws under WebGL2 as well:
shapes, strokes, masks, images, camera views, meshes, materials,
surface shaders, lights, shadows (PCF, PCSS, translucent), translucent
meshes, every effect, the tone map. The browser renderer tests run each
stream on WebGPU and WebGL2 against the native pictures.

Open:
- NVIDIA's own OpenGL ES rejects the vector pass natively ("program
  texture usage"); ANGLE-translated WebGL draws it. Firefox on Linux,
  which uses native GL, untested.
- On a visible Chromium on Intel the bloom glow comes out stronger than
  natively (SwiftShader and the tests match).
- Thumbnails under WebGL2: at most eight scenes (one WebGL context each).
