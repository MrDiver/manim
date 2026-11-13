"""The Browser app's in-page host: the same messages as over the WebSocket."""

from __future__ import annotations

from manimx.animation.runner import VirtualClock
from manimx.apps.player import PlayerService
from manimx.drivers.pictures import JpegPictures
from manimx.port import WIRE, Changed, InProcessAdapter, Play, Port, SceneUpdate
from manimx.port.messages import BINARY
from manimx.port.page import PageHost
from manimx.renderer.config import RenderConfig

from test_performance_timeline import _talk

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def _host(pictures: bool = False) -> tuple[PageHost, list[str | bytes]]:
    _, performance = _talk()
    posted: list[str | bytes] = []
    host = PageHost(lambda clock: PlayerService(performance, clock=clock, config=CONFIG), posted.append, JpegPictures() if pictures else None)
    return host, posted


def test_in_the_page_the_view_draws_and_hears_updates_as_bytes() -> None:
    host, posted = _host()
    assert host.draws
    assert isinstance(posted[0], bytes) and SceneUpdate.from_bytes(posted[0]).start
    changed = WIRE.decode(posted[1])
    assert isinstance(changed, Changed) and changed.state["time"] == 0.0


def test_up_messages_arrive_as_wire_text_and_advance_moves_the_clock() -> None:
    host, posted = _host()
    host.receive(WIRE.encode(Play()))
    host.advance(1.0)
    state = WIRE.decode(posted[-1]).state
    assert state["playing"] is True and abs(state["time"] - 1.0) < 1e-9


def test_a_view_that_opens_later_is_greeted_again() -> None:
    host, posted = _host()
    posted.clear()
    host.receive('{"type": "ViewOpened"}')
    assert SceneUpdate.from_bytes(posted[0]).start and isinstance(WIRE.decode(posted[1]), Changed)


def test_the_page_sees_what_an_in_process_view_sees() -> None:
    host, posted = _host(pictures=True)
    _, performance = _talk()
    clock = VirtualClock()
    port = Port(PlayerService(performance, clock=clock, config=CONFIG), JpegPictures())
    view = InProcessAdapter(port)
    for at in (0.5, 2.0):
        host.receive(WIRE.encode(Play()))
        view.send(Play())
        host.advance(at)
        clock.time = at
        port.tick()
    expected = [message.to_bytes() if isinstance(message, BINARY) else WIRE.encode(message) for message in view.received]
    assert posted == expected
