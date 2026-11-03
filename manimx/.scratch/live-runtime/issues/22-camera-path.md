# 22: CameraPath

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A `CameraPath` is a path node plus a progress `EditCurve`. It drives a camera along the path through a `DerivedSignal`, and the camera follows the path when you edit the curve.

**Blocked by:** 20 Edit layer, 18 Cameras as nodes and a camera per clip

**Status:** resolved

- [x] Sampling the camera follows the path at the keyed progress
- [x] Edits go through `SetKeys` like any other curve

## Answer

`CameraPath(path, camera, name=...)` (manimx/animation/nodes/camera_path.py) is a Group holding the path with a `progress` root signal; the camera follows `path.point_at(progress)`. The edit layer resolves fields through the new `Node.edit_fields()` (render fields plus `progress`), so `SetKeys("<name>", "progress", ...)` drives it. Cameras are keyed by their name. Tests: tests/test_camera_path.py.
