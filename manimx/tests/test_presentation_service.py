"""Presenting through the port: the PresentationService and an in-process view."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from manimx import _core
from manimx.animation import Scene
from manimx.animation.outputs import Output
from manimx.animation.presentation import Presentation
from manimx.animation.runner import VirtualClock
from manimx.apps.presentation import PresentationService
from manimx.drivers.pictures import JpegPictures
from manimx.port import WIRE, Back, Changed, Frame, InProcessAdapter, Input, LogGrown, Next, Port, SceneUpdate, ViewSize
from manimx.renderer.config import RenderConfig
from manimx.userland import RIGHT, Square
from manimx.userland.rate_functions import linear


class Moving(Scene):
    """Notes for the first slide."""

    def construct(self) -> None:
        square = Square(fill_opacity=1.0)
        self.add(square)
        self.play(square.animate.shift(RIGHT * 3), run_time=1, rate=linear)
        self.next_click(offline=1.0)
        self.play(square.animate.shift(RIGHT * -6), run_time=1, rate=linear)
        self.on("key:x", lambda value: None)


class Still(Scene):
    def construct(self) -> None:
        self.add(Square())


class Deck(Presentation):
    def construct(self) -> list[Scene]:
        return [Moving(), Still()]


CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def _port(draws: bool = False, **outputs: Output) -> tuple[Port, PresentationService, VirtualClock, InProcessAdapter]:
    clock = VirtualClock()
    service = PresentationService(Deck, clock=clock, config=CONFIG, **outputs)
    port = Port(service, JpegPictures())
    return port, service, clock, InProcessAdapter(port, draws=draws)


def _frame(view: InProcessAdapter, output: str = "audience") -> Frame:
    return next(m for m in reversed(view.received) if isinstance(m, Frame) and m.output == output)


def _last(view: InProcessAdapter, kind: type) -> object:
    return next(message for message in reversed(view.received) if isinstance(message, kind))


def _pixels(frame: Frame) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(frame.image)).convert("RGB")).astype(int)


def _updates(view: InProcessAdapter, output: str = "audience") -> list[SceneUpdate]:
    return [message for message in view.received if isinstance(message, SceneUpdate) and message.output == output]


def test_a_view_gets_a_frame_and_the_slide_state_when_it_connects() -> None:
    _, _, _, view = _port()
    assert _frame(view).image[:2] == b"\xff\xd8"  # a JPEG
    changed = _last(view, Changed)
    assert changed.state["slide"] == 1 and changed.state["slides"] == 2
    assert changed.state["notes"] == "Notes for the first slide."


def test_frames_follow_the_clock() -> None:
    port, _, clock, view = _port()
    first = _pixels(_frame(view))
    clock.time = 0.5
    port.tick()
    assert np.abs(_pixels(_frame(view)) - first).sum() > 0


def test_a_slide_that_holds_sends_nothing_until_the_click() -> None:
    port, _, clock, view = _port()
    clock.time = 1.5  # Moving has played to its click and waits
    port.tick()
    sent = len(view.received)
    clock.time = 2.5
    port.tick()
    assert len(view.received) == sent
    view.send(Next())
    clock.time = 3.0
    port.tick()
    assert len(view.received) > sent


def test_next_and_back_move_through_the_deck() -> None:
    port, _, clock, view = _port()
    clock.time = 1.5
    port.tick()
    view.send(Next())  # the click
    view.send(Next())  # the next slide
    assert _last(view, Changed).state["slide"] == 2
    view.send(Back())
    assert _last(view, Changed).state["slide"] == 1
    kinds = [event["kind"] for event in _last(view, LogGrown).events]
    assert kinds[-1] == "slide"


def test_inputs_reach_the_slide_and_grow_the_log() -> None:
    _, service, _, view = _port()
    view.send(Input("key:x", 1))
    assert service.runner.events[-1].name == "key:x"
    assert _last(view, LogGrown).events[-1]["name"] == "key:x"


def test_messages_survive_the_wire_encoding() -> None:
    for message in (Next(), Back(), Input("key:x", 2), ViewSize(10, 20)):
        assert WIRE.decode(WIRE.encode(message)) == message


def test_the_presenter_sees_the_next_slide_and_nothing_after_the_last() -> None:
    port, _, clock, view = _port()
    assert _frame(view, "next").image[:2] == b"\xff\xd8"
    clock.time = 1.5
    port.tick()
    view.send(Next())  # the click
    view.send(Next())  # the last slide
    assert _frame(view, "next").image == b""


def test_audience_and_next_slide_outputs_render_at_their_own_sizes() -> None:
    _, _, _, view = _port(audience=Output("audience", None, pixel_width=96, pixel_height=54), next_slide=Output("next", None, pixel_width=40, pixel_height=30))
    assert _pixels(_frame(view)).shape == (54, 96, 3)
    assert Image.open(io.BytesIO(_frame(view, "next").image)).size == (40, 30)


def test_two_views_stay_in_step_whichever_one_advances() -> None:
    port, _, _, audience = _port()
    presenter = InProcessAdapter(port)
    presenter.send(Next())
    presenter.send(Next())
    audience.send(Back())
    assert _last(audience, Changed).state == _last(presenter, Changed).state
    assert _frame(audience) == _frame(presenter)
    assert _frame(audience, "next") == _frame(presenter, "next")


def test_the_picture_takes_the_size_the_largest_view_shows_it_at() -> None:
    _, _, _, view = _port()
    view.send(ViewSize(160, 120))  # a 4:3 box: the 16:9 picture fits its width
    assert _pixels(_frame(view)).shape[:2] == (90, 160)
    view.send(ViewSize(80, 45))  # a smaller view does not shrink it
    assert _pixels(_frame(view)).shape[:2] == (90, 160)
    view.send(ViewSize(100_000, 100_000))
    assert _pixels(_frame(view)).shape[:2] == (2160, 3840)  # at most 4K


# -- views that draw the slides themselves -----------------------------------------


def test_a_view_that_draws_gets_scene_changes_instead_of_pictures() -> None:
    port, _, clock, view = _port(draws=True)
    assert not any(isinstance(message, Frame) and message.image for message in view.received)
    first = _updates(view)
    assert len(first) == 1 and first[0].start
    clock.time = 0.5
    port.tick()
    later = _updates(view)[1:]
    assert later and not any(update.start for update in later)
    assert len(later[0].views[0].update) < len(first[0].views[0].update)  # a moving square, not the whole scene again


def test_a_view_s_settings_are_sent_only_when_they_change() -> None:
    port, service, clock, view = _port(draws=True)
    clock.time = 0.5
    port.tick()
    first, later = _updates(view)[0], _updates(view)[-1]
    assert first.views[0].view != b"" and later.views[0].view == b""
    port.update(lambda: service.reload(Deck))  # a new stream sends them again
    assert _updates(view)[-1].start and _updates(view)[-1].views[0].view != b""


def test_a_back_starts_the_view_s_stream_with_a_reset() -> None:
    port, service, clock, view = _port(draws=True)
    clock.time = 1.5
    port.tick()
    view.send(Next())
    view.send(Next())  # the next slide
    view.send(Back())
    back = _updates(view)[-1]
    assert back.start
    # The whole scene, as a new stream's first update (its revision aside).
    assert _changes(back.views[0].update) == _changes(_core.Resolver().encode(service.runner.live_view()[0].root))


def _changes(update: bytes) -> bytes:
    """An encoded Update's changes: what follows the format and message
    bytes and the scene's uid and revision (two varints; core/src/wire/)."""
    at = 2
    for _ in range(2):
        while update[at] & 0x80:
            at += 1
        at += 1
    return update[at:]


def test_the_next_slide_keeps_its_stream_while_it_stays_the_upcoming_one() -> None:
    port, service, clock, view = _port(draws=True)
    clock.time = 1.5
    port.tick()
    view.send(Next())  # the click: the upcoming slide is the same, nothing new to send
    assert len(_updates(view, "next")) == 1
    view.send(Next())  # now the last slide: nothing upcoming
    assert _frame(view, "next").image == b""
    view.send(Back())  # the second slide is upcoming again, as a fresh instance: a new stream
    assert _updates(view, "next")[-1].start
    port.update(lambda: service.reload(Deck))
    assert _updates(view, "next")[-1].start


def test_each_slide_visit_and_reload_starts_a_new_stream() -> None:
    port, service, clock, view = _port(draws=True)
    clock.time = 1.5
    port.tick()
    view.send(Next())  # the click: the same visit
    assert not _updates(view)[-1].start
    view.send(Next())  # the next slide
    assert _updates(view)[-1].start
    clock.time = 2.0
    port.tick()
    view.send(Back())
    assert _updates(view)[-1].start
    port.update(lambda: service.reload(Deck))
    assert _updates(view)[-1].start


def test_views_that_draw_and_views_that_show_pictures_share_a_port() -> None:
    port, _, clock, drawing = _port(draws=True)
    pictures = InProcessAdapter(port)
    clock.time = 0.5
    port.tick()
    assert _updates(pictures) == [] and _frame(pictures).image
    assert _updates(drawing)[-1].start is False
    late = InProcessAdapter(port, draws=True)  # a reload of the page: a new view
    assert _updates(late)[0].start


def test_a_failed_reload_is_reported_and_keeps_the_deck() -> None:
    port, service, _, view = _port()
    port.update(lambda: service.report("SyntaxError: oops"))
    assert _last(view, Changed).state["error"] == "SyntaxError: oops"
    port.update(lambda: service.reload(Deck))
    assert _last(view, Changed).state["error"] is None
