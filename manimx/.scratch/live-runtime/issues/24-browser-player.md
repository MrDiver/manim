# 24: Browser app with the Player

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0001)

**What to build:** The Browser app plays a Performance in a web page.

- It runs Pyodide, the manimx core built to WASM, and WebGPU rendering.
- An in-page port adapter (plus `BroadcastChannel`) connects the same Player view.
- The loop calls `runner.advance(now)` on each animation frame. Nothing needs JSPI or greenlet.

**Blocked by:** 17 Player and Excursions (Local app)

**Status:** ready-for-agent

- [ ] An exported Performance plays in the browser with its audio
- [ ] Excursions work there too
- [ ] The view code is shared with the Local app unchanged

## Progress

Partial (milestone: in-page adapter + shared view, stub port).

- `web/page.py` `PageHost`: the port in the page; `receive(text)`,
  `advance(now)` on a VirtualClock, `post` gets the WebSocket's wire form.
  Tested to post exactly what an in-process view hears (tests/test_page_host.py).
- `player.html` (one view for both apps) picks its transport: `?channel=NAME`
  is a BroadcastChannel, otherwise the WebSocket; `?audio=URL` sets the sound.
- `static/browser.html`: host page, rAF loop, iframe with the view; its port
  is a JS `StubPort` speaking the same wire. Checked in headless Chromium:
  Play moves time and pictures.
- Missing: the core in Pyodide. No emsdk/pyodide-build here, and the core's
  wgpu+pollster renderer cannot run on Emscripten/in a page as is. See
  `scripts/build-browser-app.sh`. Audio and Excursions untested in-page.
