# 19: Live cut_to and Outputs

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:**

- `cut_to(name)` appends a SetValue to `active_camera` at "now". It is a fragment, so it is recorded and replays.
- Each window or file is its own `Output(name, clip, camera, pixel_width, pixel_height, time_offset)` with its own render pipeline.
- The presenter view's next-slide picture becomes its own Output.

**Blocked by:** 18 Cameras as nodes and a camera per clip, 06 Presenter view

**Status:** resolved

- [x] A live cut shows in the audience view and replays identically
- [x] The audience Output and the presenter Outputs render at independent sizes

## Answer

`Scene.cut_to` (from 672ae44a) already records an instant through the
authoring API, so called from an `on` handler it lands in the
SceneRunner's fragment and replays from `runner.inputs`; only a test was
missing (tests/test_multicam.py). `manimx/animation/outputs.py` adds
`Output` and `outputs_at` (one view per Output, own camera, own
time_offset). `PresentationPort` takes `audience` and `next_slide`
Outputs, each with its own size and its own StillRenderer pipeline.
Not done: an Output's camera in the port (the runner's `live_view` has
no camera argument; runner.py is being changed by tickets 10/12).
