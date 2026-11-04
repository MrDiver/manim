# 04: The renderer runs in the browser on WebGPU

**What to build:** A WebAssembly build of the renderer (wasm-pack, wgpu on WebGPU) that a page loads: it takes encoded Updates and a view's settings and draws them into a `<canvas>` at the canvas's own device pixels, every animation frame. The compositor presents to the canvas instead of reading pixels back.

**Blocked by:** 02, 03

**Status:** ready-for-agent

- [ ] A test page draws a recorded Update stream of the lazy lists deck in headless Chromium with WebGPU; its picture matches the native one (within antialiasing)
- [ ] Sharp at any canvas size; no JPEG anywhere
