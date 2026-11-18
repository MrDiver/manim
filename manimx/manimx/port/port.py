"""The Port: one Service, any number of views (ADR-0001, ADR-0003).

    port = Port(PresentationService(Deck, clock=WallClock()), JpegPictures())
    view = InProcessAdapter(port)      # or a WebSocket (port/websocket.py)
    view.send(Next())
    port.tick()                        # the host calls this on its frame loop

A **Service** (an application's runtime: presenting, the Player, the dope
sheet) says what each of its Outputs shows (:meth:`Service.shown`) and
what its state is (:meth:`Service.state`). The **Port** does the rest,
the same for every Service: it keeps the attached views, sends each
picture as a JPEG :class:`Frame` to views that show pictures and as
scene changes (:class:`SceneUpdate`) to views that draw themselves,
renders each picture once for all views, maps pointer presses to
widgets, and sends :class:`Changed` and :class:`LogGrown`.

Decisions:

* **Pictures through an adapter** (:class:`Pictures`). The port never
  imports a renderer: the Local app gives it ``JpegPictures`` (the wgpu
  renderer, drivers/pictures.py), the Browser app ``NoPictures``, since
  there every view draws.
* **Nothing is sent while nothing changes.** A Service gives each
  Output's picture a ``revision``; the same key and revision promise the
  same picture, so a slide that holds sends nothing. ``None`` means the
  picture may change every tick (a running game).
* **One Update stream per view, Output and key** (:class:`SceneStream`):
  a new key (a new slide visit, a back, a reload, a seek) starts one with
  the whole scene, so a view that joins late never needs another view's
  history.
* **Hit-testing stays in the port**: a view sends Pointer fractions of
  its picture; the port turns a press on a widget into the widget's
  Input and a press on no widget into Next, for every Service.
* **One lock** around the Service: a WebSocket adapter receives on its
  connection threads while the host ticks on its own.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from .. import _core
from ..robjects import Frame as ViewFrame
from ..renderer.config import RenderConfig
from ..robjects import ViewState
from .messages import MAX_WIDTH, Changed, Frame, Input, LogGrown, Next, Pointer, SceneUpdate, SceneView, ViewSize

if TYPE_CHECKING:
    from ..animation.nodes.widget import Widget
    from ..playback.outputs import Output

# -- what a Service gives the port -----------------------------------------------


@dataclass(frozen=True)
class StreamKey:
    """What one Update stream shows: a new key starts a new stream.
    ``visit``: the slide visit shown (or the upcoming slide's number);
    ``epoch``: what else starts the stream anew (reloads, Excursions,
    edits; None: nothing)."""

    visit: int
    epoch: int | None


@dataclass(frozen=True)
class Shown:
    """What ``output`` shows now: ``frame`` (None: nothing) at ``time``
    seconds (shaders' ``frame.time``). ``key`` starts a new Update stream
    when it changes; ``revision`` says when the picture may have changed:
    the same key and revision promise the same picture (None: it may
    change every tick)."""

    output: Output
    key: StreamKey
    revision: Hashable | None
    frame: ViewFrame | None
    time: float = 0.0


@dataclass(frozen=True)
class Widgets:
    """The widgets on an Output's picture, for pointer presses."""

    widgets: Iterable[Widget]
    value_now: Callable[[Widget], float]


class Service(Protocol):
    """An application's runtime behind the port (see the module docs)."""

    config: RenderConfig
    """The pictures' settings (an Output gives the size)."""
    effects: tuple
    """The frame composer's effects (the project's tone map, bloom)."""

    def receive(self, message: Any) -> None:
        """An up-message; a ValueError when it is not one this Service takes."""

    def tick(self) -> None:
        """Move to the Service's clock's now."""

    def shown(self) -> list[Shown]:
        """What each Output shows now."""

    def state(self) -> dict[str, Any]:
        """Plain data for the views' shell (sent as :class:`Changed`)."""

    def events(self) -> list[dict[str, Any]]:
        """Every event so far (sent as :class:`LogGrown`, the new ones each time)."""

    def widgets(self, output: str) -> Widgets | None:
        """The widgets on ``output``'s picture; None: pointer presses do nothing."""


class Pictures(Protocol):
    """Makes a picture's bytes (the Local app: a JPEG from the renderer)."""

    def render(self, frame: ViewFrame, config: RenderConfig, effects: tuple) -> bytes: ...


class NoPictures:
    """For a host where every view draws itself (the Browser app)."""

    def render(self, frame: ViewFrame, config: RenderConfig, effects: tuple) -> bytes:
        raise RuntimeError("this host makes no pictures: connect views that draw (draws=True)")


# -- views ------------------------------------------------------------------------


class Adapter(Protocol):
    """A view on a port: it gets down-messages through ``deliver``."""

    draws: bool
    """The view draws itself, so it gets :class:`SceneUpdate` instead of
    :class:`Frame` pictures."""

    def deliver(self, message: Any) -> None: ...


class SceneStream:
    """One Update stream (``Resolver.encode``) of one Output to one view
    that draws: the first update after a new :class:`StreamKey` starts a
    new stream, which opens with the whole scene (a Reset). The view
    starts a new decoder on ``start``, so both sides forget the old
    stream's values together. A view's settings go only when they differ
    from the last sent."""

    def __init__(self) -> None:
        self._resolver: _core.Resolver | None = None
        self._key: StreamKey | None = None
        self._view_settings: list[bytes] = []
        """Each view's encoded settings as last sent in this stream."""
        self._scenes: list[int] = []
        """Each view's scene (its root's uid) in this stream."""

    def update(self, output: str, key: StreamKey, frame: ViewFrame, config: RenderConfig) -> SceneUpdate:
        """The next :class:`SceneUpdate` of ``output`` showing ``frame``,
        each view seen with ``config`` and its own camera. A view that
        shows another scene than before also starts a new stream: the
        browser renderer forgets a view's old scene when it changes, so it
        must get the next one whole, even one it had before."""
        views = [frame] if isinstance(frame, ViewState) else list(frame)
        seen = [(view, dataclasses.replace(config, camera=view.camera or config.camera, camera_views=view.camera_views)) for view in views]
        return self.update_seen(output, key, seen)

    def update_seen(self, output: str, key: StreamKey, seen: list[tuple[ViewState, RenderConfig]]) -> SceneUpdate:
        """``update`` for views that come with the config to see each with
        (one render of a frame, renderer/samples.py: ``sub_frames``)."""
        scenes = [view.root.uid for view, _ in seen]
        start = self._resolver is None or key != self._key or scenes[: len(self._scenes)] != self._scenes[: len(scenes)]
        if start:
            self._resolver, self._key, self._view_settings = _core.Resolver(), key, []
        self._scenes = scenes
        assert self._resolver is not None
        scene_views, sent = [], self._view_settings
        self._view_settings = []
        for index, (view, view_config) in enumerate(seen):
            settings = _core.encode_view(view_config)
            self._view_settings.append(settings)
            same = index < len(sent) and sent[index] == settings
            scene_views.append(SceneView(b"" if same else settings, self._resolver.encode(view.root)))
        return SceneUpdate(output, start, tuple(scene_views))


@dataclass
class AttachedView:
    """An adapter attached to a port, and its Update streams by Output name."""

    adapter: Adapter
    streams: dict[str, SceneStream] = field(default_factory=dict)

    @property
    def draws(self) -> bool:
        return self.adapter.draws

    def stream(self, output: str) -> SceneStream:
        return self.streams.setdefault(output, SceneStream())


class PointerDrag:
    """Turns :class:`Pointer` messages on a picture into up-messages: a
    press grabs the widget under it (none: :class:`Next`, the next click),
    moves drag it, a release lets go. Each new widget value is an
    :class:`Input` ``widget:<name>``; a value equal to the last one sent
    for that widget (a still drag) gives nothing."""

    def __init__(self) -> None:
        self.grabbed: Widget | None = None
        """The widget the pointer pressed and has not released."""
        self._sent: dict[str, float] = {}

    def up_message(self, action: str, x: float, y: float, widgets: Iterable[Widget], value_now: Callable[[Widget], float]) -> Next | Input | None:
        """What a pointer ``action`` at world (x, y) means."""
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


def picture_to_world(view: Any, width: int, height: int, u: float, v: float) -> tuple[float, float]:
    """Fractions (u, v) of a ``width`` x ``height`` picture of ``view`` to
    the world point on the z = 0 plane seen there."""
    camera = (view if isinstance(view, ViewState) else view[0]).camera
    to_world = np.linalg.inv(camera.projection_matrix(width / height) @ camera.view_matrix())
    near, far = (to_world @ np.array([2 * u - 1, 1 - 2 * v, depth, 1.0]) for depth in (0.0, 1.0))
    near, far = near[:3] / near[3], far[:3] / far[3]
    along = 0.0 if abs(far[2] - near[2]) < 1e-12 else -near[2] / (far[2] - near[2])
    point = near + along * (far - near)
    return float(point[0]), float(point[1])


# -- the port ----------------------------------------------------------------------


class Port:
    """One Service and the views attached to it (see the module docs)."""

    def __init__(self, service: Service, pictures: Pictures) -> None:
        self.service = service
        self.pictures = pictures
        self._views: list[AttachedView] = []
        self._lock = threading.RLock()
        self._sent: dict[str, tuple] = {}
        """Per Output, what its last sent picture showed: (key, revision, size)."""
        self._widths: dict[str, int] = {}
        """Per Output, the widest picture a view asked for (ViewSize)."""
        self._logged = 0
        self._drags: dict[str, PointerDrag] = {}

    def attach(self, adapter: Adapter) -> None:
        """Send ``adapter`` everything a new view needs, then keep it informed."""
        with self._lock:
            self._publish(changed=False)  # the views already here are up to date first
            view = AttachedView(adapter)
            self._views.append(view)
            pictures: dict[str, Frame] = {}
            for shown in self.service.shown():
                self._is_new(shown)  # what every view now has
                adapter.deliver(self._picture(view, shown, pictures))
            adapter.deliver(Changed(self.service.state()))
            adapter.deliver(LogGrown(self.service.events()))

    def detach(self, adapter: Adapter) -> None:
        with self._lock:
            self._views = [view for view in self._views if view.adapter is not adapter]

    def receive(self, message: Any) -> None:
        """An up-message from a view; a ValueError when the Service does not take it."""
        with self._lock:
            if isinstance(message, Pointer):
                self._pointer(message)
            elif isinstance(message, ViewSize):
                self._resize(message)
            else:
                self.service.receive(message)
            self._publish(changed=True)

    def tick(self) -> None:
        """Move the Service to its clock's now and tell the views what changed."""
        with self._lock:
            self.service.tick()
            self._publish(changed=False)

    def update(self, change: Callable[[], Any]) -> None:
        """Run ``change`` on the Service (from another thread: a reload) and
        tell the views; what ``change`` raises comes out."""
        with self._lock:
            try:
                change()
            finally:
                self._publish(changed=True)

    # -- inside ---------------------------------------------------------------

    def _publish(self, changed: bool) -> None:
        """Send each Output whose picture can have changed, then the state
        when anything changed, then new events."""
        new = [shown for shown in self.service.shown() if self._is_new(shown)]
        events = self.service.events()
        log = [LogGrown(events[self._logged :])] if len(events) > self._logged else []
        self._logged = len(events)
        state = [Changed(self.service.state())] if changed or new else []
        if not (new or state or log):
            return
        pictures: dict[str, Frame] = {}  # each picture rendered once, for every view that shows pictures
        for view in list(self._views):
            for message in [*(self._picture(view, shown, pictures) for shown in new), *state, *log]:
                view.adapter.deliver(message)

    def _is_new(self, shown: Shown) -> bool:
        sent = (shown.key, shown.revision, self._size(shown.output))
        if shown.revision is not None and self._sent.get(shown.output.name) == sent:
            return False
        self._sent[shown.output.name] = sent
        return True

    def _picture(self, view: AttachedView, shown: Shown, pictures: dict[str, Frame]) -> Frame | SceneUpdate:
        name = shown.output.name
        if shown.frame is None:
            return Frame(name, b"")
        if view.draws:
            return view.stream(name).update(name, shown.key, shown.frame, dataclasses.replace(self.service.config, time=shown.time))
        if name not in pictures:
            width, height = self._size(shown.output)
            config = dataclasses.replace(self.service.config, pixel_width=width, pixel_height=height, time=shown.time)
            pictures[name] = Frame(name, self.pictures.render(shown.frame, config, self.service.effects))
        return pictures[name]

    def _size(self, output: Output) -> tuple[int, int]:
        """``output``'s picture size: its own, or wider when a view asked
        for more (never narrower: another view may still be that large)."""
        asked = self._widths.get(output.name, 0)
        if asked <= output.pixel_width:
            return output.pixel_width, output.pixel_height
        return asked, round(asked * output.pixel_height / output.pixel_width)

    def _resize(self, message: ViewSize) -> None:
        """Grow ``message.output``'s pictures to the box of its aspect that fills the view."""
        shown = next((s for s in self.service.shown() if s.output.name == message.output), None)
        if shown is None:
            return
        aspect = shown.output.pixel_width / shown.output.pixel_height
        width = min(MAX_WIDTH, int(message.width), int(message.height * aspect))
        self._widths[message.output] = max(self._widths.get(message.output, 0), width)

    def _pointer(self, message: Pointer) -> None:
        """Hit-test ``message`` against the widgets on its Output's picture
        (see :class:`PointerDrag`); what it means goes to the Service."""
        widgets = self.service.widgets(message.output)
        shown = next((s for s in self.service.shown() if s.output.name == message.output), None)
        if widgets is None or shown is None or shown.frame is None:
            return
        x, y = picture_to_world(shown.frame, shown.output.pixel_width, shown.output.pixel_height, message.x, message.y)
        drag = self._drags.setdefault(message.output, PointerDrag())
        up = drag.up_message(message.action, x, y, widgets.widgets, widgets.value_now)
        if up is not None:
            self.service.receive(up)


class InProcessAdapter:
    """A view in the same process: what it sends goes straight to the
    port; what comes down is kept in ``received``. ``draws``: the view
    draws itself (:class:`SceneUpdate`, no pictures)."""

    def __init__(self, port: Port, draws: bool = False) -> None:
        self.port = port
        self.draws = draws
        self.received: list[Any] = []
        port.attach(self)

    def send(self, message: Any) -> None:
        self.port.receive(message)

    def deliver(self, message: Any) -> None:
        self.received.append(message)


__all__ = [
    "Adapter",
    "AttachedView",
    "InProcessAdapter",
    "NoPictures",
    "Pictures",
    "PointerDrag",
    "Port",
    "SceneStream",
    "Service",
    "Shown",
    "StreamKey",
    "Widgets",
    "picture_to_world",
]
