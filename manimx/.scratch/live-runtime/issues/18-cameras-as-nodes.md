# 18: Cameras as nodes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Cameras are nodes animated like any other node, and they are never drawn.

- `Scene.add_camera(Camera("close"))` adds one; `PreparedScene.cameras[0]` is the scene camera.
- `Clip.camera` is a camera name, or None to follow the discrete `active_camera` signal.
- The plan reads all cameras, and `ScenePlan.frame_at(camera=)` renders through any of them.
- `Timeline.add` drops the one-clip-per-scene check, so several clips can show the same scene (NLE multicam).

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** resolved

- [x] Two clips of one scene render from different cameras (`test_two_clips_of_one_scene_render_from_different_cameras`)
- [x] A multicam benchmark stays near the prototype's numbers (`test_multicam_benchmark_near_prototype` prints ms/frame for 1, 2 and 4 clips; it has no threshold, so it is checked by reading its output)
- [x] Port the cameras prototype tests (`tests/test_multicam.py`)

## Answer

Done in 672ae44a. `Scene.add_camera()` adds a scene camera, recorded like
`Scene.camera` and never drawn; `PreparedScene.cameras[0]` is
`Scene.camera`. `active_camera` is a DISCRETE RootSignal holding a camera
*name* (not an index, so cuts stay valid when cameras are added);
`cut_to()` records an instant on it. `Clip.camera` names the camera a clip
shows, None following `active_camera`; `ScenePlan.frame_at(camera=)`
renders through any camera. `Timeline.add`/`insert` accept several clips
of one prepared scene (multicam); each clip is evaluated on its own.
