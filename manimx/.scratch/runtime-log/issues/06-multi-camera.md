Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 02

## Question

How do multiple cameras work? Options are cameras as nodes, the Clip choosing its camera, and several outputs at once, replacing today's single `animation.Camera` per Scene. Decide how `CameraView` fits in and whether two clips of one scene are packed twice.

## Answer

Cameras are nodes (`add_camera`). `Clip.camera` picks a camera by name, or None to follow the discrete `active_camera` signal. A live `cut_to` is a fragment. Each window or file is an `Output` with its own pipeline. Several clips of one scene are allowed and correct, at about 0.3–0.7 ms per extra clip for 2k nodes. See design.md §3.9 and prototypes/cameras.
