# 06: Presenter view

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A presenter view window. It shows the current slide, the next slide, the speaker notes and a timer. The slide pictures come from the renderer; the notes, timer and controls are an HTML shell around them. It stays in sync with the audience view through the port.

**Blocked by:** 05 WallClock, WebSocket port adapter, audience view

**Status:** resolved

- [x] The audience view and the presenter view stay in sync when you advance from either one
- [x] The notes come from the docstrings
- [x] The timer shows the elapsed time

## Answer

`/presenter` on `python -m manimx.web.present` (static/presenter.html): current slide (Frame), next slide (new NextFrame port message, None after the last), notes from the docstrings, time since start and on this slide. Both views are views on one PresentationPort, so advancing from either moves both.
