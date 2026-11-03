# 04: Presentation and PresentationRunner

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A `Presentation` is a scene whose `construct()` returns slide scene instances. A `PresentationRunner` drives it from Python:

- `next` goes to the next click, and from the last click to the next slide
- `back` adds a back-step and shows the previous slide at its last state
- other inputs go to the current slide
- each slide has its own clock, and returning to a slide continues it
- speaker notes come from the slide's docstring, and `presenter_view(...)` returns plain data
- `offline_timeline()` renders the whole deck as a video, with no Performance

**Blocked by:** 03 next_click(offline=…) holds

**Status:** resolved

- [x] Any scene works both as a slide and on its own
- [x] Runner tests cover next, back (with the back-step recorded and time only moving forward), and slide clocks
- [x] `presenter_view` returns the current slide, the next slide, the notes and the elapsed time
- [x] An example deck renders offline to video

## Answer

`manimx/animation/presentation.py`: `Presentation`, `PresentationRunner` (one `SceneRunner` per slide on its own `VirtualClock`, run only while shown), `Visit`, `PerformanceEvent`, `presenter_view`, `speaker_notes`, `offline_timeline`. `offline_timeline` renames each clip's events to `<clip name>:<event>`, so clicks no longer clash between clips. Example deck: `manimx/examples/slide_deck.py`. Tests: `tests/test_presentation.py`. Performance/Player stay for tickets 07, 15, 17.
