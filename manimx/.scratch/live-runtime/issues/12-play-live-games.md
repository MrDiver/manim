# 12: play_live games

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `self.play_live(simulation)`:

- It reserves an order range and runs `step(dt)` on every 60 Hz tick, setting `RootSignal`s directly.
- Every `chunk_ticks` (default 30) it appends one `Keyframes` placement per touched signal, recording every tick.
- It ends with a hold on `<name>:end`. The outro goes in `self.on("<name>:end", fn)`.
- The live frame comes from a core `FrameState` that carries versions.
- A static animation that overlaps the live segment raises a clear error.

**Blocked by:** 09 Rust append paths

**Status:** resolved

- [x] The per-tick cost stays flat over a long game (benchmark)
- [x] Scrubbing a recorded game matches the live frames exactly
- [x] Replaying the inputs rebuilds the same game
- [x] Port the games prototype tests

## Answer

`Scene.play_live(simulation, name=None)` records a `LivePart` on the
compiler and holds on `<name>:end`; a static animation still running
raises. The game code is `animation/live.py` (`LiveGame`,
`RecordedChunk`); the runner only starts it at its hold, routes inputs
(`key:<k>` sets `simulation.held`), steps it after each tick's inputs, and
on the end (by `until()` or the input) gives the segment its length and
fires `<name>:end`, whose handlers run as a fragment (the outro). Chunks
take orders through `_insert_at_now` and stay out of the plan until a read
(`SceneRunner.prepared`, a fragment), which also closes the open chunk.
`FrameState(kinds, values, versions)` in the core: the live frame uses the
Python signal versions on a scene graph of its own. Scrub vs live: equal
to 1e-9 (float sums of keyframe times; 1.4e-11 worst over 18 s). Per tick
incl. live frame, 10 nodes, median: 0.134 / 0.135 / 0.136 ms at tick
60 / 600 / 6000; a chunk close 0.1–0.4 ms. Tests: `tests/test_live_games.py`.
