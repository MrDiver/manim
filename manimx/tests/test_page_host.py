"""The Browser app's in-page adapter: the same messages as over the WebSocket."""

from __future__ import annotations

from manimx.renderer.config import RenderConfig
from manimx.web.page import PageHost
from manimx.web.player import PlayerPort
from manimx.web.port import Changed, Frame, InProcessAdapter, Play, decode, encode

from test_performance_timeline import _talk

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def _host() -> tuple[PageHost, list[str | bytes]]:
    _, performance = _talk()
    posted: list[str | bytes] = []
    return PageHost(lambda clock: PlayerPort(performance, clock=clock, config=CONFIG), posted.append), posted


def test_a_view_hears_a_frame_as_bytes_and_changed_as_json() -> None:
    host, posted = _host()
    assert isinstance(posted[0], bytes) and posted[0][:2] == b"\xff\xd8"  # a JPEG, as the WebSocket sends it
    changed = decode(posted[1])
    assert isinstance(changed, Changed) and changed.state["time"] == 0.0


def test_up_messages_arrive_as_wire_text_and_advance_moves_the_clock() -> None:
    host, posted = _host()
    host.receive(encode(Play()))
    host.advance(1.0)
    state = decode(posted[-1]).state
    assert state["playing"] is True and abs(state["time"] - 1.0) < 1e-9


def test_the_page_sees_what_an_in_process_view_sees() -> None:
    host, posted = _host()
    _, performance = _talk()
    from manimx.animation.runner import VirtualClock

    clock = VirtualClock()
    view = InProcessAdapter(PlayerPort(performance, clock=clock, config=CONFIG))
    for at in (0.5, 2.0):
        host.receive(encode(Play()))
        view.send(Play())
        host.advance(at)
        clock.time = at
        view.port.tick()  # type: ignore[attr-defined]
    expected = [message.image if isinstance(message, Frame) else encode(message) for message in view.received]
    assert posted == expected
