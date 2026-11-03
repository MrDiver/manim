# 01: Unique placement orders

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Every placement in a scene gets an order that is unique across the whole scene, and building the plan rejects duplicates. This is the prefactor that fragments and live parts need: today equal orders cross-wire contributions in the plan.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Placement orders are unique across a scene, including nested compilers and segments
- [x] Building the plan raises a clear error on a duplicate order
- [x] A test reproduces the old cross-wiring and passes now
- [x] All existing tests and example scenes are unchanged

## Answer

`SceneCompiler.order` is one counter per scene and there is only one compiler per `prepare()`, so orders were already unique across segments. `ScenePlan` now raises `ValueError` when two placements share an order. Tests in `tests/test_plan.py`: uniqueness across a `wait_for`, and a duplicated order (as an appended fragment or edit would make) is rejected.
