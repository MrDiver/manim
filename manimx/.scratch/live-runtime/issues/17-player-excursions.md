# 17: Player and Excursions (Local app)

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A Player view plays a Performance timeline with its audio.

- Pausing at t forks a `SceneRunner` for the slide shown, by replaying that slide's inputs up to t. That fork is the **Excursion**: the viewer can use the widgets and games.
- Playing drops the fork and continues from the Performance.
- Excursions are never saved.

**Blocked by:** 15 Performance.timeline(), 11 Widgets

**Status:** resolved

- [x] Frames after resuming are pixel-identical to the recording
- [x] Inputs made during an Excursion never reach the Performance

## Answer

`manimx/animation/player.py`: `Player` plays `Performance.timeline()`;
`pause(t)` builds an `Excursion`, a fresh SceneRunner for the shown slide
fed that slide's recorded inputs up to its clock at `t`; `resume()`/play
drops it. `manimx/web/player.py`: `PlayerPort` (up Play, Pause, Seek,
Pointer, Input; down Frame, Changed) served by `present.serve`, view
`static/player.html` (play/pause, scrub bar with a mark per slide shown,
audio from `/audio.wav`). Run: `python -m manimx.web.player talk.performance`.
Tests: tests/test_player.py, tests/test_player_port.py.
