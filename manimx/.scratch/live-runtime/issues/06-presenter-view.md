# 06: Presenter view

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A presenter view window. It shows the current slide, the next slide, the speaker notes and a timer. The slide pictures come from the renderer; the notes, timer and controls are an HTML shell around them. It stays in sync with the audience view through the port.

**Blocked by:** 05 WallClock, WebSocket port adapter, audience view

**Status:** ready-for-agent

- [ ] The audience view and the presenter view stay in sync when you advance from either one
- [ ] The notes come from the docstrings
- [ ] The timer shows the elapsed time
