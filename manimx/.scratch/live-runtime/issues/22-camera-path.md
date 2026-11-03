# 22: CameraPath

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A `CameraPath` is a path node plus a progress `EditCurve`. It drives a camera along the path through a `DerivedSignal`, and the camera follows the path when you edit the curve.

**Blocked by:** 20 Edit layer, 18 Cameras as nodes and a camera per clip

**Status:** ready-for-agent

- [ ] Sampling the camera follows the path at the keyed progress
- [ ] Edits go through `SetKeys` like any other curve
