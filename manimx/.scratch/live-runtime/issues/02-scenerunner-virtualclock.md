# 02: SceneRunner(VirtualClock) behind prepare()

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0002)

**What to build:** A `SceneRunner` with a `VirtualClock`. `Scene.prepare()` runs through it. With no inputs, every scene gives the same result as `prepare()` does today: this is the phase-0 gate.

Interface shape (from the prototypes): `SceneRunner(scene, clock)`, `send(Input)`, `advance(to)`, `live_frame()`, `prepared`, `inputs`.

**Blocked by:** 01 Unique placement orders

**Status:** ready-for-agent

- [ ] `SceneRunner` exposes the interface above; inputs are stamped to a 60 Hz tick grid
- [ ] `prepare()` is implemented on top of the runner
- [ ] Gate test: for every example and project scene, the values match `prepare()`, compared by node order (very large scenes are marked slow)
- [ ] All existing tests pass
