# 3. Applications are packages put together

Date: 2026-11-13
Status: accepted

## Context

manimx is turning into several products: offline videos (with a Kdenlive
export), live presentations, interactive videos (a recorded talk the
viewer can pause and try out), and a playground in the browser. Each has
a mode for authoring and a mode for viewers. They share almost all of
their parts, and the user wants those parts to be pieces that can be put
together in different ways: any source of animation, either time model,
any renderer, any output, any host.

An architecture review on 2026-11-13 found the parts mostly there but
coupled in places that stop them from being swapped:

- `web/port.py` imports the native `StillRenderer`, so no port runs
  without wgpu (and so none runs in the browser).
- `animation` imports `renderer` (`RenderConfig`, the camera).
- `animation/scene`, `runner`, `live`, `plan` and `nodes` import each
  other in a cycle.
- The three ports (`PresentationPort`, `PlayerPort`, `DopeSheetPort`)
  each write the same view, picture and pointer code; the editor's
  `PreviewServer` bypasses the port with its own HTTP API.
- `_core` is one crate: evaluation and the wgpu renderer build together.

## Decision

The parts are library packages in eight layers. A layer depends only on
layers below it; an application only puts packages together.

| Layer | Holds | Must not know |
|---|---|---|
| 1 Model | signals, nodes, the camera as a node, the compiler, `PreparedScene` | renderers, time models, hosts |
| 2 Sources | code (`construct()`), a scene document (GUI/JSON, later), `EditLayer`, recordings (`InputTake`, `Performance`) | who plays them |
| 3 Drivers | `Timeline` (any time), `SceneRunner`/`PresentationRunner` (live, forward) | how a picture is made |
| 4 Bridge | `Resolver`: render object trees to world Updates; the wire format | Python scene classes |
| 5 Renderers | wgpu, WebGPU (`BrowserRenderer`), Cycles: Updates in, pixels out or drawn | time, scenes, sources |
| 6 Outputs | frame level: `FrameSink`; timeline level: Exporters (OTIO, the player file) | renderer internals |
| 7 Port | the Service protocol, attached views, picture or Updates per view, Adapters | what a Service does |
| 8 Applications | CLI commands, the authoring UI, the Player | — |

Rules:

- **Seams are data formats or narrow protocols.** World Updates, the
  project's `manimx.json`, the player file, a scene document: they can
  be stored, sent and compared, and read the same in Python, Rust and JS.
- **A seam only where two adapters exist.** Renderers, transports and
  outputs have them; everything else stays plain code.
- **One Service per application, on the shared port package.** A
  Service gives the port what it shows (render object trees per Output,
  each with a key that changes when the picture may) and its state; the
  port does the rest. Services differ (the editor jumps in time,
  presenting only moves forward), so they are not merged into one.
- **Production is a file.** Authoring applications export files; viewers
  play them with views and packages that already exist (the Player view,
  `BrowserRenderer`, a port that plays a file). Python is loaded only
  where a viewer interacts.
- **Cycles stays native.** From the browser it is reached only through
  an adapter that sends Updates to a native process and gets pixels back.
- **The Rust core follows the layers** as separate crates: evaluation,
  resolve + wire, the wgpu renderer, the web front end. Pyodide (314,
  Python 3.14) builds only the first two.

## Order

Each step is useful alone:

1. The port package and the Service protocol (pictures through an
   injected adapter, not `StillRenderer`).
2. The editor as a fourth Service on the port (ticket 26 of live-runtime).
3. The player file: its Exporter and a port that plays it.
4. Split the Rust crates; Pyodide 314; the playground.
5. Untangle `animation` into model and drivers; `RenderConfig` out of the model.
6. The scene document as a GUI source.

## Progress

All six steps are done (2026-11-13): the Port and Services
(manimx/port, manimx/apps), the editor on the port, the player file and
manimx publish, the core's renderer feature, Pyodide 314 and the
playground, the model apart from playback (manimx/playback) and the
render snapshots in manimx/robjects, and scene documents
(manimx/sources). Open: a document's node edits are not on the dope
sheet's undo stack.

2026-11-14: the playground is the editor itself, alone in the page.
The editor's requests are answered by one `EditorApi` with two hosts
(the HTTP server; Python in the page, apps/editor/browser.py), the
port's socket by the page host, and the project's files are kept by a
store port (views/stores.js: a folder through the File System Access
API where it exists, else IndexedDB with ZIP import and export). The
single-scene playground page is gone. tests/test_architecture.py checks
the layers above, that the page's modules load without what Pyodide
lacks, and that the page asks only what the API answers.

## Alternatives considered

- **One Service for every application.** Rejected: it would have to
  jump, run forward, record and edit at once, a wide shallow interface.
- **A separate player program.** Rejected: the Player view, the browser
  renderer and the in-page host already exist; only a port that reads a
  file is missing.
- **Rewriting in one go.** Rejected: steps 1 to 3 pay off before the
  costly steps 5 and 6.

## Consequences

- No package may import a sibling's implementation; tests use in-memory
  adapters (`InProcessAdapter`, `VirtualClock`, a picture adapter that
  counts) instead of a GPU or a socket.
- ADR-0001 (two hosts) and ADR-0002 (compile static, react with
  fragments) stand; this ADR says how their parts are cut.
- The OTIO export (`drivers/session.py`) becomes an Exporter of the
  editor's Service, with one video per scene clip.

The overview this came from: the architecture review of 2026-11-13
(layers 0 to 3, assessment and target picture).
