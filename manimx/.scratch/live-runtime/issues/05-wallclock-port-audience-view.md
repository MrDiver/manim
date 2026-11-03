# 05: WallClock, WebSocket port adapter, audience view

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0001)

**What to build:** Presenting a deck full-screen from the Local app.

- A `WallClock` maps real time to ticks.
- The ADR-0001 port carries `Frame`, `LogGrown` and `Changed` down and `Input`, `UICommand`, `Next` and `Back` up. Its first adapter is a WebSocket, which replaces the long-poll.
- The audience view is an HTML page that shows the frames from the manimx renderer and sends keys as inputs.

**Blocked by:** 04 Presentation and PresentationRunner

**Status:** resolved

- [x] Views talk only to the port and never know which host they run in
- [x] A port test drives a runner through an in-process adapter
- [x] You can present the example deck full-screen with arrow keys and click

## Answer

`WallClock` already existed (runner.py). `manimx/web/port.py` holds the
messages, `PresentationPort` (renders JPEG Frames, sends Changed and
LogGrown) and `InProcessAdapter`; `tests/test_port.py` drives it.
`manimx/web/present.py` is the WebSocket adapter (stdlib, RFC 6455) and
serves `static/audience.html`:
`python -m manimx.web.present manimx.examples.slide_deck:Deck`.
The editor preview (server.py) still uses its long-poll; moving it onto
the port is left for the presenter view / editor tickets.
