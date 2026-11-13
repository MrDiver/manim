"""The Port on its own: a fake Service and a counting picture adapter, no GPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from manimx.playback.outputs import Output
from manimx.port import WIRE, Changed, Frame, InProcessAdapter, Input, LogGrown, Next, Pointer, Port, SceneUpdate, SceneView, Shown, StreamKey, ViewSize, Widgets
from manimx.port.messages import Seek
from manimx.renderer.config import RenderConfig
from manimx.robjects import ViewState
from manimx.robjects import RGroup


ROOT = RGroup()


@dataclass
class Fake:
    """A Service whose picture changes when ``revision`` does."""

    config: RenderConfig = RenderConfig(pixel_width=64, pixel_height=36)
    effects: tuple = ()
    revision: Any = 0
    key: int = 0
    ticks: int = 0
    received: list[Any] | None = None
    log: list[dict[str, Any]] | None = None
    widget: Any = None

    def receive(self, message: Any) -> None:
        if isinstance(message, Seek):
            raise ValueError("not a message for the fake")
        (self.received if self.received is not None else []).append(message)

    def tick(self) -> None:
        self.ticks += 1

    def shown(self) -> list[Shown]:
        frame = (ViewState(ROOT, self.config.camera),)
        return [Shown(Output("main", None, pixel_width=64, pixel_height=36), StreamKey(self.key, None), self.revision, frame)]

    def state(self) -> dict[str, Any]:
        return {"revision": self.revision}

    def events(self) -> list[dict[str, Any]]:
        return self.log or []

    def widgets(self, output: str) -> Widgets | None:
        return Widgets([] if self.widget is None else [self.widget], lambda widget: 0.0)


class Counting:
    """Pictures as the frame's size, counted."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def render(self, frame: Any, config: RenderConfig, effects: tuple) -> bytes:
        self.sizes.append((config.pixel_width, config.pixel_height))
        return b"picture"


def _port(**fields: Any) -> tuple[Port, Fake, Counting]:
    service = Fake(received=[], **fields)
    pictures = Counting()
    return Port(service, pictures), service, pictures


def test_a_new_view_gets_the_picture_the_state_and_the_log() -> None:
    port, _, _ = _port(log=[{"kind": "slide"}])
    view = InProcessAdapter(port)
    assert [type(m) for m in view.received] == [Frame, Changed, LogGrown]
    assert view.received[0] == Frame("main", b"picture")


def test_nothing_is_sent_while_the_revision_stays() -> None:
    port, service, _ = _port()
    view = InProcessAdapter(port)
    sent = len(view.received)
    port.tick()
    port.tick()
    assert service.ticks == 2 and len(view.received) == sent
    service.revision = 1
    port.tick()
    assert [type(m) for m in view.received[sent:]] == [Frame, Changed]


def test_a_picture_without_revision_is_sent_every_tick() -> None:
    port, _, pictures = _port(revision=None)
    InProcessAdapter(port)
    port.tick()
    port.tick()
    assert len(pictures.sizes) == 3


def test_each_picture_is_rendered_once_for_every_view() -> None:
    port, service, pictures = _port()
    views = [InProcessAdapter(port) for _ in range(3)]
    rendered = len(pictures.sizes)
    service.revision = 1
    port.tick()
    assert len(pictures.sizes) == rendered + 1
    assert all(view.received[-2] == Frame("main", b"picture") for view in views)


def test_a_view_that_draws_gets_updates_and_no_picture_is_rendered() -> None:
    port, service, pictures = _port()
    view = InProcessAdapter(port, draws=True)
    service.revision = 1
    port.tick()
    updates = [m for m in view.received if isinstance(m, SceneUpdate)]
    assert pictures.sizes == [] and [u.start for u in updates] == [True, False]
    service.key = 1  # a new key starts a new stream
    port.tick()
    assert [m for m in view.received if isinstance(m, SceneUpdate)][-1].start


def test_an_up_message_reaches_the_service_and_sends_the_state() -> None:
    port, service, _ = _port()
    view = InProcessAdapter(port)
    view.send(Input("key:a", True))
    assert service.received == [Input("key:a", True)]
    assert isinstance(view.received[-1], Changed)


def test_a_message_the_service_does_not_take_fails_the_same_for_every_service() -> None:
    port, _, _ = _port()
    with pytest.raises(ValueError, match="not a message"):
        port.receive(Seek(1.0))


def test_a_larger_view_gets_a_larger_picture() -> None:
    port, _, pictures = _port()
    view = InProcessAdapter(port)
    view.send(ViewSize(640, 1000, "main"))
    assert pictures.sizes[-1] == (640, 360)
    view.send(ViewSize(100, 100, "main"))  # never smaller again
    port.service.revision = 1  # type: ignore[attr-defined]
    port.tick()
    assert pictures.sizes[-1] == (640, 360)


def test_a_press_on_no_widget_is_next_and_on_a_widget_its_input() -> None:
    port, service, _ = _port()
    view = InProcessAdapter(port)
    view.send(Pointer("down", 0.5, 0.5, "main"))
    assert service.received == [Next()]

    class Knob:
        name = "knob"

        def hit(self, x: float, y: float) -> bool:
            return True

        def pointer(self, action: str, x: float, y: float, value: float) -> float:
            return 0.25

    service.widget, service.received = Knob(), []
    view.send(Pointer("down", 0.5, 0.5, "main"))
    view.send(Pointer("move", 0.6, 0.5, "main"))  # the same value: nothing new
    assert service.received == [Input("widget:knob", 0.25)]


def test_an_update_from_another_thread_is_published() -> None:
    port, service, _ = _port()
    view = InProcessAdapter(port)
    port.update(lambda: setattr(service, "revision", 5))
    assert view.received[-1] == Changed({"revision": 5})


def test_pictures_and_updates_travel_as_binary_messages() -> None:
    frame = Frame("next", b"\xff\xd8jpeg")
    assert frame.to_bytes() == b"\x02\x04next\xff\xd8jpeg" and Frame.from_bytes(frame.to_bytes()) == frame
    assert Frame.from_bytes(Frame("next", b"").to_bytes()).image == b""
    update = SceneUpdate("next", True, (SceneView(b"view", b"\xffupdate"), SceneView(b"", b"u2")))
    data = update.to_bytes()
    # kind, name, start, view count; per view: settings and update, each u32-length-prefixed
    assert data == b"\x01\x04next\x01\x02" b"\x04\x00\x00\x00view\x07\x00\x00\x00\xffupdate" b"\x00\x00\x00\x00\x02\x00\x00\x00u2"
    assert SceneUpdate.from_bytes(data) == update


def test_text_messages_survive_the_wire() -> None:
    for message in (Next(), Input("key:x", 2), Pointer("down", 0.1, 0.2, "player"), ViewSize(10, 20), Seek(1.5), Changed({"a": 1})):
        assert WIRE.decode(WIRE.encode(message)) == message
    with pytest.raises(ValueError):
        WIRE.decode('{"type": "Nothing"}')


def test_a_view_that_shows_another_scene_starts_a_new_stream() -> None:
    from manimx.port.port import SceneStream

    config = RenderConfig(pixel_width=64, pixel_height=36)
    first, second = RGroup(), RGroup()
    stream = SceneStream()
    key = StreamKey(0, None)
    assert stream.update("main", key, (ViewState(first, config.camera),), config).start
    assert not stream.update("main", key, (ViewState(first, config.camera),), config).start
    # The same key, another scene: the browser renderer forgets the old one, so this one comes whole.
    assert stream.update("main", key, (ViewState(second, config.camera),), config).start
    assert stream.update("main", key, (ViewState(first, config.camera),), config).start
