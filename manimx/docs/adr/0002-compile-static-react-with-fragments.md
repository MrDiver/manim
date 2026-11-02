# 2. Compile static, react with fragments

Date: 2026-11-02
Status: proposed (autonomous session; pending the user's review)

## Context

manimx needs presentations with clicks, widgets and games, both as slides and standalone. It also needs recorded Performances, a Player with Excursions, and a browser app (Pyodide).

The first idea was to suspend a plain `construct()` with greenlet whenever it waits on live input. That does not work in the browser: greenlet does not exist in Pyodide, and `pyodide.ffi.run_sync` (JSPI) can only pause on JavaScript promises and only reaches about 73% of browsers.

## Decision

Nothing ever suspends.

- `construct()` runs once to its end, exactly as today (ARCHITECTURE §13 "Two passes" stays).
- **Waiting** is a hold: a `Segment` that waits for an event (`wait_for`, `next_click(offline=1.0)`).
- **Reacting** is a handler (`self.on(input, fn)`). When an input arrives, `SceneRunner` runs the handler with a compiler whose cursor is at "now", and the placements it makes are appended to the growing `PreparedScene` as a fragment.
- **Games** are live Simulations (`play_live`). They tick on a fixed grid, set signals directly, and append `Keyframes` chunks (`RecordedChunk`), so the cost per tick stays flat.
- **Determinism:** inputs are stamped to ticks, and replaying the same inputs on a `VirtualClock` rebuilds the same `PreparedScene`. The Player, Excursions and Performance export are built on this.
- **Author rule:** code that depends on a live outcome goes in a handler on that live part's end event.

## Alternatives considered

- **greenlet:** native only, so it is rejected for the browser. See ticket 12.
- **generators or `async construct()`:** viral `yield from`, and the user rejected it.
- **A thread per scene:** Pyodide has no threads.
- **Re-running `construct()` from the start for each input:** quadratic for games, and it hides cost from the author.

## Consequences

- The same code runs natively and in Pyodide; the browser only calls `advance(now)` once per animation frame.
- Every existing scene keeps working unchanged (the phase-0 gate).
- Static code written after a live part cannot read that part's outcome. Authors must use a handler on the end event.
- The core needs append paths: `Evaluator.add_entries`, `SceneGraph.add_nodes`, a dirty-slot list, and unique placement orders.

Evidence is in `manimx/.scratch/runtime-log/prototypes/` (fragments, games, presentation, evaluator, edit-layer) and `design.md`.
