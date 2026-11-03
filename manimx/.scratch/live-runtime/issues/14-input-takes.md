# 14: InputTakes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** You can save a run's inputs as an `InputTake(name, inputs, end, tick_rate)` in `takes/<Scene>.json`. You choose one take per scene, like a voice take, and offline rendering replays it. Keyframes are not takes.

**Blocked by:** 12 play_live games

**Status:** resolved

- [x] Recording, saving, choosing and rendering a take gives the performed game
- [x] A take that no longer fits the edited code is reported, not replayed silently
- [x] Port the takes prototype tests

## Answer

`manimx/animation/takes.py`: `InputTake`, `SceneTakes` (takes/<Scene>.json, `chosen`), `record`, `InputTake.from_runner`, `render_take`. `Project.prepare` replays the chosen take. A take stores `ends`, the tick each live part ended on; a replay ending elsewhere raises `TakeMismatch` (a `ProjectError` from the project) instead of replaying silently. A take cut off mid-game is closed when made, by appending the game's end input, so the outro runs. Tests: tests/test_takes.py with the frozen project tests/projects/pong.
