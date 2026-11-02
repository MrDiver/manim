# Fragments: findings

Saved from agent A's report. The agent's harness blocked it from writing this file, so I wrote it from its report.

Code is in this folder: `runner.py`, `test_fragments.py` (10 tests, all pass) and `bench.py`. Nothing under `manimx/manimx/` was changed.

## What works

- **Handlers.** `self.on(name, fn)` runs `fn` at "now" with the normal authoring API, and whatever it places is added to the `PreparedScene`. A handler that runs during a hold extends that segment and pushes later segments back if needed.
- **`next_click`.** Live, it waits for a click event. Offline it becomes `wait(1.0)`, or the click is fired automatically 1 s into the hold. Both give the same length.
- **Ticks.** `every_tick(fn)` runs at 60 Hz, and inputs are snapped to tick indices.
- **Determinism.** Replaying the recorded inputs on a fresh runner gives an identical Log.
- **Retiming.** `Clip.set_speed` and `set_scale` still work on the grown scene.
- **Rule for fragments.** A fragment is inserted into authoring order at "now". Later static code on the same signal still runs, starting from wherever the fragment left the value.

## Costs

| Case | Cost (ms) |
|---|---|
| Fragment + next `state_at`, 10 nodes | 0.2 + 0.04 (full plan rebuild: +0.6) |
| Fragment + next `state_at`, 5,000 nodes | 5–23 + 7–20 (full rebuild: about 300) |
| Game tick touching 50 signals, at tick 600, 10 nodes | 18, then `state_at` 37 |
| Game tick touching 50 signals, at tick 600, 5,000 nodes | 171, then `state_at` 194 |

Tick cost grows quadratically, because every tick adds track entries. Handlers that add new nodes force a full plan rebuild.

## New names

`ReactiveScene` (`on`, `every_tick`, `next_click`), `ClickScene`, `FragmentCompiler`, `SceneRunner`, `Input`, `offline_click_events`, `log_of`, `"click:<n>"`.
