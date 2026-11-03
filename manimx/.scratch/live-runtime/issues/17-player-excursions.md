# 17: Player and Excursions (Local app)

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A Player view plays a Performance timeline with its audio.

- Pausing at t forks a `SceneRunner` for the slide shown, by replaying that slide's inputs up to t. That fork is the **Excursion**: the viewer can use the widgets and games.
- Playing drops the fork and continues from the Performance.
- Excursions are never saved.

**Blocked by:** 15 Performance.timeline(), 11 Widgets

**Status:** ready-for-agent

- [ ] Frames after resuming are pixel-identical to the recording
- [ ] Inputs made during an Excursion never reach the Performance
