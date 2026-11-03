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

**Status:** ready-for-agent

- [ ] Any scene works both as a slide and on its own
- [ ] Runner tests cover next, back (with the back-step recorded and time only moving forward), and slide clocks
- [ ] `presenter_view` returns the current slide, the next slide, the notes and the elapsed time
- [ ] An example deck renders offline to video
