# 1. Hexagonal runtime with two hosts

Date: 2026-11-02
Status: accepted

## Context

manimx gains present mode, interactive slides, a Player for recorded Performances, and editors (dope sheet, curves, viewport). These need to run in two places:

- **Local app**: native Python plus the Rust core. It does the heavy work (Cycles, high-quality recording, big GPU scenes) and serves its views as web pages. There is no built-in code editor.
- **Browser app**: Pyodide plus the Rust core built for WASM, rendering with WebGPU. It exists only for the playground and the Player, which lets pupils play with widgets during an Excursion. It has a built-in code editor.

The user wants as little divergence between the two as possible.

## Decision

The runtime is the core of a hexagon. Every View (audience view, presenter view, Player, timeline, code editor) reaches it through ports:

- frames and changes go down to the views
- inputs and commands go up to the runtime

(Note, 2026-11-03: as built, `manimx/web/port.py` also carries `NextFrame`
down, for the presenter view's next slide, and `Pointer`, `Play`, `Pause`
and `Seek` up, for widgets and the Player. They fit the same two
directions; the decision is unchanged.)

Each host supplies an adapter:

- the local app uses a WebSocket to the native process
- the browser app uses in-page calls, and `BroadcastChannel` for a second window

Views, runtime Python and Rust core are the same code in both hosts. Only the adapter and the set of enabled views differ. Every picture of a scene, including the slide pictures in the presenter view, comes from the manimx renderer. HTML provides only the shell: text, controls and layout.

## Alternatives considered

- **Native windows** (no browser) for the local app. Rejected: the browser app would need a second UI.
- **Drawing the whole GUI with manimx nodes.** Rejected: text entry, menus and layout are what HTML is good at.
- **The browser app as the only host.** Rejected: Cycles, recording and heavy scenes need the native process.

## Consequences

- No view may depend on how it is connected to the runtime.
- Multi-window behaviour is the adapter's job.
- The web playground is the last roadmap step, and it is cheap because the views already exist.
