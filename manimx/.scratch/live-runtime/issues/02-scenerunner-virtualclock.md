# 02: SceneRunner(VirtualClock) behind prepare()

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0002)

**What to build:** A `SceneRunner` with a `VirtualClock`. `Scene.prepare()` runs through it. With no inputs, every scene gives the same result as `prepare()` does today: this is the phase-0 gate.

Interface shape (from the prototypes): `SceneRunner(scene, clock)`, `send(Input)`, `advance(to)`, `live_frame()`, `prepared`, `inputs`.

**Blocked by:** 01 Unique placement orders

**Status:** resolved

- [x] `SceneRunner` exposes the interface above; inputs are stamped to a 60 Hz tick grid
- [x] `prepare()` is implemented on top of the runner
- [x] Gate test: for every example and project scene, the values match `prepare()`, compared by node order (very large scenes are marked slow)
- [x] All existing tests pass

## Answer

`manimx/animation/runner.py`: `SceneRunner(scene, clock)`, `VirtualClock`, `WallClock`, `Input`. The runner compiles the scene once when made; `Scene.prepare()` is `SceneRunner(self, VirtualClock()).prepared`. `send` stamps to the next tick, `advance` runs ticks and records `inputs` as (tick, name, value); inputs do nothing else yet (handlers, fragments: later tickets). `live_frame()` holds at the first segment waiting for an event, since no events fire yet. Gate: `tests/test_scene_runner.py`, over `manimx.examples` and the frozen projects in `tests/projects` (the largest takes ~6 s, so nothing is marked slow; Dice is not among the frozen projects).
