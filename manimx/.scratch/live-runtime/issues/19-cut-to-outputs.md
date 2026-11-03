# 19: Live cut_to and Outputs

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:**

- `cut_to(name)` appends a SetValue to `active_camera` at "now". It is a fragment, so it is recorded and replays.
- Each window or file is its own `Output(name, clip, camera, pixel_width, pixel_height, time_offset)` with its own render pipeline.
- The presenter view's next-slide picture becomes its own Output.

**Blocked by:** 18 Cameras as nodes and a camera per clip, 06 Presenter view

**Status:** ready-for-agent

- [ ] A live cut shows in the audience view and replays identically
- [ ] The audience Output and the presenter Outputs render at independent sizes
