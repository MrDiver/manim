# Map: runtime + Log architecture

Type: wayfinder:map

## Destination

One spec for the whole manimx design, built on a live runtime that writes an append-only Log. It covers:

- interactive widgets
- games as slides within a deck
- offline video rendering
- recording and takes
- multi-camera
- the data model of the Blender-like editor (viewport, camera paths, keyframes)

The spec is phased into a roadmap that ends with a web playground (WASM + WebGPU). It is ready for `/to-spec` → `/to-tickets`.

## Notes

- Scope is manimx only, the user's prototype. Trunk is not involved.
- Code-first: every capability is usable from Python alone (render one scene, play one deck). The GUI is an optional client and talks to the core only through the interface that Python code uses.
- Decided before this map (memory `runtime-log-architecture`, 2026-11-02):
  - The live runtime plus the append-only Log is the base. The timeline is generated from it.
  - `construct()` stays plain code and is suspended with greenlet.
  - Slides are separate scenes.
  - Split markers stay, so retiming never re-runs `construct()`.
- Editor UX (gizmos, panels) comes later, but the data model must make it natural to add.
- A `/grill-with-docs` session afterwards will decide which editor features are needed and in what order.
- Every ticket is grilled with the `grilling` and `domain-modeling` skills, one design decision per message.
- Names come from the Python code. New terms go into `manimx/GLOSSARY.md`.
- Grilled on 2026-11-02 (terms in `manimx/GLOSSARY.md`, hosts in `docs/adr/0001-hexagonal-runtime-two-hosts.md`):
  - A Presentation is a kind of scene that returns its slides.
  - `next_click(offline=1.0)`.
  - Time in a Performance only moves forward.
  - The Performance records raw audio, exported to Kdenlive and the transcript.
  - The Player plays a Performance, and Excursions are thrown away.
  - The GUI is a sidecar: an HTML shell, and every scene picture comes from the manimx renderer.
- Roadmap:
  - 0 foundation (runtime + Log, all current features green)
  - 1 present mode
  - 2 widgets and games
  - 3 Performance export
  - 4 dope sheet and curves
  - 5 viewport camera paths and gizmos
  - 6 browser app (Player, then playground)
- Architecture write-up: `/tmp/architecture-review-20261102-runtime.html`
- Sources:
  - `manimx/ARCHITECTURE.md`
  - `/tmp/architecture-review-20261102-live.html`

## Decisions so far

The entries below were decided in the autonomous session of 2026-11-02/03, are **pending user review**, and are backed by prototypes. Full design: [design.md](design.md). ADR: [0002](../../docs/adr/0002-compile-static-react-with-fragments.md).
- [Names](issues/01-names.md): SceneRunner, PresentationRunner, Fragment, Hold, Live part, Output, InputTake. The Log is the growing PreparedScene.
- [Log vs PreparedScene](issues/02-log-vs-prepared-scene.md): grow PreparedScene, with unique placement orders.
- [Greenlet determinism](issues/03-greenlet-determinism.md): obsolete. Nothing suspends; inputs are stamped to ticks and replayed.
- [Game as slide](issues/04-game-as-slide.md): `play_live` holds on `<name>:end`, and the outro is a handler on that event.
- [Widget model](issues/05-widget-model.md): a Node owning a value signal, with DerivedSignals and `on()` handlers reacting.
- [Multi-camera](issues/06-multi-camera.md): cameras are nodes, `Clip.camera`, a live `cut_to`, one `Output` per window.
- [Keyframes and camera paths](issues/07-keyframes-camera-paths.md): EditLayer keyed by NodeKey, a sidecar JSON file, SetKeys.
- [Takes and recording](issues/08-takes-recording.md): InputTake in `takes/<Scene>.json`. Keyframes are not takes.
- [World contract](issues/09-world-contract-changes.md): Remove and Move changes; the non-owning selection is still open.
- [Code-first seam](issues/10-code-first-seam.md): Python uses the runners directly, and views use the ADR-0001 port.
- [ADR two passes](issues/11-adr-two-passes.md): ADR-0002. The two passes are extended, not reversed.
- [Greenlet in Pyodide](issues/12-greenlet-in-pyodide.md): greenlet doesn't run there. `pyodide.ffi.run_sync` (JSPI) is the browser adapter, with one suspend point that has two adapters.

## Not yet specified

- **Web playground (last roadmap step):** shipping manimx as a webpage with WebGPU rendering, using either WASM Rust plus Pyodide or another route. Graduates once the code-first seam is settled.
- **GUI:** how the viewport splits (edit, present, play), the push channel that replaces the long-poll, and how the GUI reaches the core.
- **NLE editing of Logs:** how today's Timeline, Clip and `MonotoneMap` editing operate on Logs.
- **World-space authoring inside regrouped nodes:** shifting in world space while inside a turned `Group`.

## Out of scope

- Editor UX details such as gizmos and panels. They come later and are decided in the follow-up `/grill-with-docs` session.
