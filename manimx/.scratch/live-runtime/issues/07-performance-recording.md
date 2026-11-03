# 07: Performance recording

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Presenting records a `Performance`:

- the visits
- the `PerformanceEvent`s (clicks, back-steps, slide changes, inputs) on the presentation's clock
- each slide's inputs
- the raw audio from the microphone

It is saved to disk and loads back.

**Blocked by:** 05 WallClock, WebSocket port adapter, audience view

**Status:** ready-for-agent

- [ ] A test round-trips a Performance through save and load
- [ ] Replaying each slide's inputs on a VirtualClock rebuilds the live slides exactly
- [ ] The raw audio is kept unchanged and aligned to the event clock
