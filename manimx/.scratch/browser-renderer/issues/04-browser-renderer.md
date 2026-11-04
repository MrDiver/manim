# 04: The renderer runs in the browser on WebGPU

**What to build:** A WebAssembly build of the renderer (wasm-pack, wgpu on WebGPU) that a page loads: it takes encoded Updates and a view's settings and draws them into a `<canvas>` at the canvas's own device pixels, every animation frame. The compositor presents to the canvas instead of reading pixels back.

**Blocked by:** 02, 03

**Status:** done

- [x] A test page draws a recorded Update stream of the lazy lists deck in headless Chromium with WebGPU; its picture matches the native one (within antialiasing)
- [x] Sharp at any canvas size; no JPEG anywhere

## Comments

tests/test_browser_renderer.py plays tests/browser/lazy_lists.wire (300
ticks, a click at tick 240, 1.5 MB) through core/web/test.html in headless
Chromium (WebGPU on the Intel GPU) at device pixel ratios 1 and 2.5: the
canvas is drawn at 640x360 and 1600x900 device pixels, and both pictures
equal the native ones pixel for pixel (largest difference 0). The test
needs core/web/pkg (wasm-pack) and `PLAYWRIGHT_CORE`; without them it is
skipped. `checked_shader` did not block: on wasm shader errors go to the
console, and the test fails on any console error.
