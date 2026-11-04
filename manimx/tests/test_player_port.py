"""The Player behind the port: play, pause, explore, scrub."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from manimx.animation.runner import VirtualClock
from manimx.renderer.config import RenderConfig
from manimx.web.player import PlayerPort
from manimx.web.port import Changed, Frame, InProcessAdapter, Input, Pause, Play, Seek, decode, encode

from test_performance_timeline import _talk

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def _port() -> tuple[PlayerPort, VirtualClock, InProcessAdapter]:
    _, performance = _talk()
    clock = VirtualClock()
    port = PlayerPort(performance, clock=clock, config=CONFIG)
    return port, clock, InProcessAdapter(port)


def _last(view: InProcessAdapter, kind: type) -> object:
    return next(message for message in reversed(view.received) if isinstance(message, kind))


def _pixels(frame: Frame) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(frame.image)).convert("RGB")).astype(int)


def test_playing_moves_through_the_recording_with_the_clock() -> None:
    port, clock, view = _port()
    state = _last(view, Changed).state
    assert state["playing"] is False and state["time"] == 0.0 and state["duration"] > 4.9
    view.send(Play())
    clock.time = 1.0
    port.tick()
    state = _last(view, Changed).state
    assert state["playing"] is True and abs(state["time"] - 1.0) < 1e-9
    assert state["slide_name"] == "Intro"


def test_after_an_excursion_play_shows_the_recording_pixel_for_pixel() -> None:
    port, clock, view = _port()
    view.send(Seek(1.75))
    recorded = _pixels(_last(view, Frame))
    view.send(Pause())
    assert _last(view, Changed).state["exploring"] is True
    view.send(Input("key:space", 3.0))
    clock.time = 1.0
    port.tick()  # the excursion's square moves on
    assert not np.array_equal(_pixels(_last(view, Frame)), recorded)
    view.send(Play())
    assert np.array_equal(_pixels(_last(view, Frame)), recorded)
    assert [name for _, name, _ in port.player.performance.visit_inputs[0]].count("key:space") == 1


def test_a_drawing_player_gets_one_stream_per_shown_visit_pause_and_seek() -> None:
    from manimx.web.port import SceneUpdate

    _, performance = _talk()
    clock = VirtualClock()
    port = PlayerPort(performance, clock=clock, config=CONFIG)
    view = InProcessAdapter(port, draws=True)
    starts = lambda: [m.start for m in view.received if isinstance(m, SceneUpdate)]  # noqa: E731
    assert not any(isinstance(m, Frame) for m in view.received) and starts() == [True]
    view.send(Play())
    clock.time = 0.5
    port.tick()
    assert starts()[-1] is False  # playing on in the same visit
    view.send(Pause())
    assert starts()[-1] is True  # the Excursion: a slide of its own
    clock.time = 1.0
    port.tick()
    assert starts()[-1] is False
    view.send(Seek(0.25))
    assert starts()[-1] is True
    view.send(Seek(port.player.duration))  # another visit
    assert starts()[-1] is True


def test_play_pause_and_seek_travel_as_json() -> None:
    for message in (Play(), Pause(), Seek(2.5)):
        assert decode(encode(message)) == message
