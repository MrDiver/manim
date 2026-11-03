# 12: play_live games

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `self.play_live(simulation)`:

- It reserves an order range and runs `step(dt)` on every 60 Hz tick, setting `RootSignal`s directly.
- Every `chunk_ticks` (default 30) it appends one `Keyframes` placement per touched signal, recording every tick.
- It ends with a hold on `<name>:end`. The outro goes in `self.on("<name>:end", fn)`.
- The live frame comes from a core `FrameState` that carries versions.
- A static animation that overlaps the live segment raises a clear error.

**Blocked by:** 09 Rust append paths

**Status:** ready-for-agent

- [ ] The per-tick cost stays flat over a long game (benchmark)
- [ ] Scrubbing a recorded game matches the live frames exactly
- [ ] Replaying the inputs rebuilds the same game
- [ ] Port the games prototype tests
