Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 02, 06

## Question

How do hand-set keyframes and camera paths live in the Log as an edited layer merged with the animations from `construct()`? Decide the precedence rules and what happens to the hand-edited layer when `construct()` re-runs. Gizmo editing must be natural to add later.

## Answer

The edit layer: `NodeKey` (name, else Class#n; unmatched keys become orphans), `EditCurve` (ABSOLUTE spliced in by time, RELATIVE last), a sidecar edits/<Scene>.json, `SetKeys`, and `CameraPath` (path plus progress curve). See design.md §3.6 and prototypes/edit-layer.
