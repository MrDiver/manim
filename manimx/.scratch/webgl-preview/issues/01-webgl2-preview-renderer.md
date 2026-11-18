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
