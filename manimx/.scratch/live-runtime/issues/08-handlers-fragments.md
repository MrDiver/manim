# 08: Handlers and fragments

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0002)

**What to build:** `self.on(input, fn)`. When the input arrives, the runner runs `fn`. It uses the normal authoring API with a cursor at "now", and what it plays is appended to the growing `PreparedScene` as a fragment.

- A fragment placed during a hold extends that hold.
- Later static animations on the same signal start from wherever the fragment left the value.
- Each fragment reserves a range of placement orders.

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** resolved

- [x] Determinism: the same (tick, name, value) inputs give equal prepared scenes
- [x] Scrubbing behind "now" stays pure data, and NLE retiming still works after fragments
- [x] Port the fragments prototype tests

## Answer

`Scene.on(name, fn)`; `SceneRunner` keeps the `SceneCompiler` from `Scene._prepare()` and runs handlers with its cursor at "now" (`SceneCompiler.at_cursor` makes authoring reads see values at the cursor). A fragment takes the orders right after the last placement starting at or before now; later orders move up, so orders stay unique and contiguous. A fragment past its segment's end extends that segment and pushes later ones back. An input named like a segment's `waits_for` releases the hold (minimal, until ticket 03). The plan is rebuilt per fragment. Tests: `tests/test_scene_handlers.py` (next_click and every_tick prototype tests left to tickets 03 and the games ticket).
