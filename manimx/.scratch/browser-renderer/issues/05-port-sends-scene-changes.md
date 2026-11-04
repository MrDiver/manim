# 05: The views draw the slides themselves

**What to build:** When a view's browser has WebGPU, the port sends it scene changes instead of JPEG pictures, and the audience view, the presenter view (current and next slide) and the Player draw them with the browser renderer. A browser without WebGPU keeps getting pictures, as now.

- A view says which it wants when it connects; the port keeps one Update stream per slide visit (a new visit, a back, a reload start it with a Reset).
- Hit-testing widgets stays in the port (pointer fractions, as now).

**Blocked by:** 04

**Status:** done

- [x] Presenting the lazy lists deck and Pong in Chromium draws in the page at 60 fps at full screen size, sharp on a HiDPI screen
- [x] Back, reload, the Player's pause and seek work with the stream
- [x] Without WebGPU the views fall back to pictures

**Done (br-05):** `PresentationPort` and `PlayerPort` send `SceneUpdate`
to views connected with `/port?draws=1` (port.py: `SceneStream`, one per
view, picture and visit). drawing.js loads the WebAssembly package from
`/pkg/` (built into manimx/web/static/pkg, git-ignored, shipped in
wheels; core/README.md). Tests: tests/test_port.py, test_player_port.py,
test_views_draw.py (headless Chromium, with and without WebGPU).

Measured in headless Chromium (Intel GPU), 1920x1080 viewport, frames
drawn per second while the slide moves: lazy lists 61 (dpr 1), Pong 62
(dpr 2, 3840x2160 device pixels), a moving square 60.25 at dpr 1 and 2;
the browser's draw call takes about 0.5 ms. A held slide draws nothing.

Review (br-review): the browser renderer now takes the project's
effects (`/look` carries `encode_effects`: tone map, bloom, shader
effects) and draws every view of a frame (a SceneUpdate has one
SceneView per view). tests/test_browser_renderer.py checks both
against the native renderer (cases `bloom`, `two_views`). Still not in
the browser: `RenderSamples` (motion blur sub-frames).
