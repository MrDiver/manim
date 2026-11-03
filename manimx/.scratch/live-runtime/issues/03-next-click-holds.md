# 03: next_click(offline=…) holds

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `self.next_click(offline=1.0)` inside a scene. Run live, the scene holds until a click arrives. Rendered offline, the click becomes a wait of `offline` seconds, and `0` skips it. The click stays an editable hold in the NLE.

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** resolved

- [x] A runner test: the scene holds until a `next` input, then continues at that tick
- [x] Offline rendering waits `offline` seconds; `offline=0` skips the click
- [x] Retiming in the NLE treats a click like any other hold

## Answer

`next_click(offline)` is a `wait_for("click:<n>")` whose `Segment.offline`
is set. `Timeline._place` (not live) starts an unfired click segment
`offline` seconds after the previous one ends; firing `click:<n>` retimes
it like any hold. `SceneRunner` releases the n-th click hold at the tick
of the n-th `Input("next")` (early ones queue). Tests in
`tests/test_scene_runner.py`.
