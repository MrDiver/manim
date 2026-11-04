"""The runtime port (ADR-0001): how every View reaches a running presentation.

Up (view to runtime): :class:`Next`, :class:`Back`, :class:`Input`,
:class:`UICommand`. Down (runtime to views): :class:`Frame` (a picture
from the manimx renderer), :class:`Changed` (plain data for the shell:
slide number, notes, times) and :class:`LogGrown` (the Performance events
added since the view last heard).

    port = PresentationPort(Deck, clock=WallClock())
    view = InProcessAdapter(port)      # or a WebSocket (web/present.py)
    view.send(Next())
    port.tick()                        # the host calls this on its frame loop

A view never knows its host: it only sends up-messages and handles
down-messages. An adapter is anything with ``deliver(message)``, attached
with :meth:`PresentationPort.attach`. :func:`encode` and :func:`decode`
are the wire form shared by every adapter that crosses a process or page
(JSON text; a Frame travels as its JPEG bytes).

Decisions:

* **The port renders.** Frames are JPEG bytes from the manimx renderer,
  so a view needs no GPU code and the browser app can later swap in
  WebGPU pictures behind the same message.
* **A Frame only when the picture can have changed:** after a tick that
  moved the slide's clock, or after an up-message. A held slide still
  ticks, which costs a render per tick; that is fine for a deck.
* **NextFrame for the presenter view**, sent only when the next slide or
  the time it would be entered at changes, so it costs one render per
  slide change. It travels as JSON (base64), not binary, so views that
  read every binary message as the current picture stay unchanged.
* **Each picture is an Output** (``audience``, ``next_slide``) with its
  own size and its own render pipeline, so the presenter window's small
  next-slide picture never rebuilds the audience's pipeline.
* **One lock** around the runner: the WebSocket adapter receives on its
  connection threads while the host ticks on its own.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import threading
from dataclasses import dataclass, field
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import numpy as np
from PIL import Image

from ..animation.nodes.widget import Widget
from ..animation.outputs import Output
from ..animation.presentation import Presentation, PresentationRunner, presenter_view
from ..animation.runner import Clock
from ..drivers.stills import StillRenderer
from ..renderer.config import RenderConfig, ViewState

# -- up ------------------------------------------------------------------------


@dataclass(frozen=True)
class Next:
    """The next click, or the next slide."""


@dataclass(frozen=True)
class Back:
    """The previous slide."""


@dataclass(frozen=True)
class Input:
    """Any other input for the current slide (a key, a widget value)."""

    name: str
    value: Any = None


@dataclass(frozen=True)
class Pointer:
    """A pointer ``action`` ("down", "move", "up") at (x, y) on the picture,
    as fractions of its width and height from the top left. The port maps
    it to a widget (an Input) or, a press on no widget, to Next."""

    action: str
    x: float
    y: float


@dataclass(frozen=True)
class ViewSize:
    """The size in device pixels (CSS size times ``devicePixelRatio``) a
    view shows the slide's picture at. The port draws the picture at the
    largest 16:9 size any view asked for, up to :data:`MAX_WIDTH`, so the
    browser never enlarges it."""

    width: int
    height: int


MAX_WIDTH = 3840
"""The widest picture the port draws (4K), however large a view is."""


@dataclass(frozen=True)
class Play:
    """Play a recorded Performance from where it shows (Player)."""


@dataclass(frozen=True)
class Pause:
    """Pause the Player; the viewer may explore the slide (an Excursion)."""


@dataclass(frozen=True)
class Seek:
    """Show the Player's recording at ``time`` seconds."""

    time: float


@dataclass(frozen=True)
class UICommand:
    """A command for the runtime itself, not the slide (none handled yet)."""

    name: str
    value: Any = None


# -- down ----------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """The current slide's picture, JPEG bytes."""

    image: bytes


@dataclass(frozen=True)
class NextFrame:
    """The next slide as it will look when entered, JPEG bytes; None after
    the last slide. Sent when that picture can have changed (the slide
    changed), for the presenter view."""

    image: bytes | None


@dataclass(frozen=True)
class Changed:
    """Plain data for the shell (see ``presenter_view``)."""

    state: dict[str, Any]


@dataclass(frozen=True)
class LogGrown:
    """Performance events added since the last LogGrown."""

    events: list[dict[str, Any]] = field(default_factory=list)


UP = {cls.__name__: cls for cls in (Next, Back, Input, Pointer, ViewSize, Play, Pause, Seek, UICommand)}
DOWN = {cls.__name__: cls for cls in (Changed, LogGrown)}


def encode(message: Any) -> str:
    """A message (not a Frame, which travels as bytes) as JSON text; bytes
    (a NextFrame's picture, once per slide) as base64."""
    fields = {key: base64.b64encode(value).decode() if isinstance(value, bytes) else value for key, value in dataclasses.asdict(message).items()}
    return json.dumps({"type": type(message).__name__, **fields})


def decode(text: str) -> Any:
    """The up- or down-message in ``text``; ValueError if it is not one."""
    data = json.loads(text)
    cls = {**UP, **DOWN}.get(data.pop("type", None)) if isinstance(data, dict) else None
    if cls is None:
        raise ValueError(f"not a port message: {text[:80]!r}")
    return cls(**data)


class Adapter(Protocol):
    def deliver(self, message: Any) -> None: ...


class Views:
    """The adapters attached to one port: every port (presenting, the
    Player, the dope sheet) keeps its views here and sends to all of them."""

    def __init__(self) -> None:
        self._adapters: list[Adapter] = []

    def add(self, adapter: Adapter, greeting: list[Any]) -> None:
        """Attach ``adapter`` and send it ``greeting`` (what a new view needs)."""
        self._adapters.append(adapter)
        for message in greeting:
            adapter.deliver(message)

    def remove(self, adapter: Adapter) -> None:
        if adapter in self._adapters:
            self._adapters.remove(adapter)

    def send(self, messages: list[Any]) -> None:
        for adapter in list(self._adapters):
            for message in messages:
                adapter.deliver(message)


def jpeg(pixels: np.ndarray) -> bytes:
    """RGBA ``pixels`` as the JPEG bytes a :class:`Frame` carries."""
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGBA").convert("RGB").save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


class PointerDrag:
    """Turns :class:`Pointer` messages on a slide into up-messages: a press
    grabs the widget under it (none: :class:`Next`, the slide's next
    click), moves drag it, a release lets go. Each new widget value is an
    :class:`Input` ``widget:<name>``; a value equal to the last one sent
    for that widget (a still drag) gives nothing."""

    def __init__(self) -> None:
        self.grabbed: Widget | None = None
        """The widget the pointer pressed and has not released."""
        self._sent: dict[str, float] = {}

    def up_message(self, action: str, x: float, y: float, widgets: Iterable[Widget], value_now: Callable[[Widget], float]) -> Next | Input | None:
        """What a pointer ``action`` at world (x, y) means; ``widgets`` are
        the slide's, ``value_now`` gives a widget's value now."""
        if action == "down":
            self.grabbed = next((w for w in widgets if w.hit(x, y)), None)
            if self.grabbed is None:
                return Next()
        widget = self.grabbed
        if widget is None:
            return None
        if action == "up":
            self.grabbed = None
        value = widget.pointer(action, x, y, value_now(widget))
        if value is None or value == self._sent.get(widget.name):
            return None
        self._sent[widget.name] = value
        return Input(f"widget:{widget.name}", value)


class PresentationPort:
    """A :class:`PresentationRunner` behind the port."""

    def __init__(
        self,
        presentation: type[Presentation],
        clock: Clock | None = None,
        config: RenderConfig | None = None,
        audience: Output | None = None,
        next_slide: Output | None = None,
        effects: tuple = (),
    ) -> None:
        self.runner = PresentationRunner(presentation, clock)
        self.effects = effects
        """The frame composer's effects (the project's tone map, bloom)."""
        self.error: str | None = None
        """Why the last reload failed (shown in the presenter view), or None."""
        self.config = config or RenderConfig(pixel_width=1280, pixel_height=720)
        size = {"pixel_width": self.config.pixel_width, "pixel_height": self.config.pixel_height}
        self.audience = audience or Output("audience", None, **size)
        """The current slide's picture (:class:`Frame`); its clip is the runner's."""
        self.next_slide = next_slide or Output("next", None, **size)
        """The presenter's next-slide picture (:class:`NextFrame`)."""
        self._renderers = {self.audience.name: StillRenderer(keep=1), self.next_slide.name: StillRenderer(keep=1)}
        self._views = Views()
        self._lock = threading.RLock()
        self._logged = 0
        self._shown: tuple[int, float] | None = None
        self._upcoming_shown: int | None = None
        self._drag = PointerDrag()

    def attach(self, adapter: Adapter) -> None:
        """Send ``adapter`` everything a new view needs, then keep it informed."""
        with self._lock:
            events = [dataclasses.asdict(event) for event in self.runner.events]
            self._views.add(adapter, [Frame(self._picture()), NextFrame(self._next_picture()), Changed(self._state()), LogGrown(events)])

    def detach(self, adapter: Adapter) -> None:
        with self._lock:
            self._views.remove(adapter)

    def receive(self, message: Any) -> None:
        """An up-message from a view."""
        with self._lock:
            if isinstance(message, Next):
                self.runner.next()
            elif isinstance(message, Back):
                self.runner.back()
            elif isinstance(message, Input):
                self.runner.input(message.name, message.value)
            elif isinstance(message, Pointer):
                self._pointer(message)
            elif isinstance(message, ViewSize):
                self._resize(message)
            elif not isinstance(message, UICommand):
                raise ValueError(f"not an up-message: {message!r}")
            self._shown = None
            self._publish()

    def reload(self, presentation: type[Presentation]) -> None:
        """Present ``presentation`` (the deck after an edit) at the same step.
        What its code raises comes out, and the deck shown stays as it was."""
        with self._lock:
            self.runner.reload(presentation)
            self.error = None
            self._shown = self._upcoming_shown = None
            self._publish()

    def report(self, error: str | None) -> None:
        """Show ``error`` (a failed reload) in the presenter view until a save fixes it."""
        with self._lock:
            self.error = error
            self._views.send([Changed(self._state())])

    def tick(self) -> None:
        """Advance to the clock's now and tell the views what changed."""
        with self._lock:
            self.runner.advance(max(self.runner.now, self.runner.clock.now()))
            self._publish()

    # -- inside ---------------------------------------------------------------

    def _pointer(self, message: Pointer) -> None:
        """Hit-test ``message`` against the current slide's widgets (see
        :class:`PointerDrag`)."""
        scene = self.runner.runner()
        x, y = picture_to_world(self.runner.live_view(), self.audience, message.x, message.y)
        up = self._drag.up_message(message.action, x, y, scene.widgets().values(), scene.value_now)
        if isinstance(up, Next):
            self.runner.next()
        elif isinstance(up, Input):
            self.runner.input(up.name, up.value)

    def _resize(self, message: ViewSize) -> None:
        """Grow the audience picture to the 16:9 box that fills ``message``'s
        size (never shrink it: another view may still be that large)."""
        width = min(MAX_WIDTH, int(message.width), int(message.height * 16 / 9))
        if width > self.audience.pixel_width:
            self.audience = dataclasses.replace(self.audience, pixel_width=width, pixel_height=round(width * 9 / 16))

    def _publish(self) -> None:
        shown = (len(self.runner.visits), self.runner.local)
        messages: list[Any] = []
        if shown != self._shown:
            self._shown = shown
            messages += [Frame(self._picture()), Changed(self._state())]
        upcoming = self._upcoming()
        if upcoming != self._upcoming_shown:
            self._upcoming_shown = upcoming
            messages.append(NextFrame(self._next_picture()))
        if len(self.runner.events) > self._logged:
            messages.append(LogGrown([dataclasses.asdict(event) for event in self.runner.events[self._logged :]]))
            self._logged = len(self.runner.events)
        self._views.send(messages)

    def _state(self) -> dict[str, Any]:
        return {**presenter_view(self.runner), "error": self.error}

    def _upcoming(self) -> int | None:
        k = self.runner.current + 1
        return k if k < len(self.runner.slides) else None

    def _next_picture(self) -> bytes | None:
        """The next slide as it is entered (every visit starts it from its beginning)."""
        k = self._upcoming()
        if k is None:
            return None
        return self._jpeg(self.runner.runner(k).live_view(), self.next_slide)

    def _picture(self) -> bytes:
        return self._jpeg(self.runner.live_view(), self.audience)

    def _jpeg(self, view: Any, output: Output) -> bytes:
        config = dataclasses.replace(self.config, pixel_width=output.pixel_width, pixel_height=output.pixel_height)
        return jpeg(self._renderers[output.name].render(view, config, self.effects))


def picture_to_world(view: Any, output: Output, u: float, v: float) -> tuple[float, float]:
    """Fractions (u, v) of ``output``'s picture of ``view`` to the world
    point on the z = 0 plane seen there."""
    camera = (view if isinstance(view, ViewState) else view[0]).camera
    aspect = output.pixel_width / output.pixel_height
    to_world = np.linalg.inv(camera.projection_matrix(aspect) @ camera.view_matrix())
    near, far = (to_world @ np.array([2 * u - 1, 1 - 2 * v, depth, 1.0]) for depth in (0.0, 1.0))
    near, far = near[:3] / near[3], far[:3] / far[3]
    along = 0.0 if abs(far[2] - near[2]) < 1e-12 else -near[2] / (far[2] - near[2])
    point = near + along * (far - near)
    return float(point[0]), float(point[1])


class InProcessAdapter:
    """A view in the same process: what it sends goes straight to the port;
    what comes down is kept in ``received``."""

    def __init__(self, port: PresentationPort) -> None:
        self.port = port
        self.received: list[Any] = []
        port.attach(self)

    def send(self, message: Any) -> None:
        self.port.receive(message)

    def deliver(self, message: Any) -> None:
        self.received.append(message)


__all__ = [
    "Back",
    "Changed",
    "Frame",
    "InProcessAdapter",
    "Input",
    "LogGrown",
    "Next",
    "NextFrame",
    "Pause",
    "Play",
    "Pointer",
    "PointerDrag",
    "PresentationPort",
    "Seek",
    "UICommand",
    "ViewSize",
    "Views",
    "picture_to_world",
    "decode",
    "encode",
    "jpeg",
]
