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
