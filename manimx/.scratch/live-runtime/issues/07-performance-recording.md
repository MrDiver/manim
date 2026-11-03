# 07: Performance recording

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Presenting records a `Performance`:

- the visits
- the `PerformanceEvent`s (clicks, back-steps, slide changes, inputs) on the presentation's clock
- each slide's inputs
- the raw audio from the microphone

It is saved to disk and loads back.

**Blocked by:** 05 WallClock, WebSocket port adapter, audience view

**Status:** resolved

- [x] A test round-trips a Performance through save and load
- [x] Replaying each slide's inputs on a VirtualClock rebuilds the live slides exactly
- [x] The raw audio is kept unchanged and aligned to the event clock

## Answer

`manimx/animation/performance.py`: `PerformanceRecorder(runner, audio_source)` gives a `Performance` (visits, events, per-slide stamped inputs and clock ends, raw `AudioRecording` with the presentation time of its first sample). `save`/`load` use one stored zip (`performance.json` + `audio.wav`, same PCM bytes). `replay()` rebuilds each slide on a VirtualClock. Audio comes through an `AudioSource` protocol (tests use a fake); `python -m manimx.web.present DECK --record PATH` records the microphone via optional `sounddevice` and saves on Ctrl+C. Tests: `tests/test_performance.py`.
