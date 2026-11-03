"""Several cameras per scene, a camera per clip, cuts (design.md 3.9)."""

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Cameras are nodes animated like any other node, and they are never drawn.

- `Scene.add_camera(Camera("close"))` adds one; `PreparedScene.cameras[0]` is the scene camera.
- `Clip.camera` is a camera name, or None to follow the discrete `active_camera` signal.
- The plan reads all cameras, and `ScenePlan.frame_at(camera=)` renders through any of them.
- `Timeline.add` drops the one-clip-per-scene check, so several clips can show the same scene (NLE multicam).

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** ready-for-agent

- [ ] Two clips of one scene render from different cameras
- [ ] A multicam benchmark stays near the prototype's numbers
- [ ] Port the cameras prototype tests
