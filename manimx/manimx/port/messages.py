"""The messages between views and a Service, and their wire form.

Up (view to Service): :class:`Next`, :class:`Back`, :class:`Input`,
:class:`Pointer`, :class:`ViewSize`, :class:`Play`, :class:`Pause`,
:class:`Seek`, plus whatever a Service adds of its own (the dope sheet's
edits). Down (port to views): :class:`Frame` (a picture), :class:`SceneUpdate`
(scene changes for a view that draws), :class:`Changed` (plain data for
the view's shell) and :class:`LogGrown` (events added since the last).

Wire form, shared by every adapter that crosses a process or a page:

* a :class:`Frame` or a :class:`SceneUpdate` is one binary message
  (:meth:`Frame.to_bytes`, :meth:`SceneUpdate.to_bytes`), told apart by
  its first byte;
* everything else is JSON text (:class:`Wire`).

Decisions:

* **One picture message for every Output.** A Frame names its Output
  (``audience``, ``next``, ``player``, ``dopesheet``), so a view with
  several pictures (the presenter view) needs no message type per
  picture; an empty image means the Output shows nothing (after the
  last slide).
* **Binary with a kind byte.** Pictures are JPEG bytes and updates are
  bytes; a kind byte and the Output's name in front let one reader
  (static/drawing.js) tell them apart without base64.
* **A Service adds messages by extending a Wire**, not by writing its own
  encode and decode (the dope sheet's keys, undo and redo).
"""

from __future__ import annotations

import dataclasses
import json
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

# -- up ------------------------------------------------------------------------


@dataclass(frozen=True)
class Next:
    """The next click, or the next slide."""


@dataclass(frozen=True)
class Back:
    """The previous slide."""


@dataclass(frozen=True)
class Input:
    """Any other input for what is shown (a key, a widget value)."""

    name: str
    value: Any = None


@dataclass(frozen=True)
class Pointer:
    """A pointer ``action`` ("down", "move", "up") at (x, y) on the picture
    of ``output``, as fractions of its width and height from the top left.
    The port maps it to a widget (an :class:`Input`) or, a press on no
    widget, to :class:`Next`."""

    action: str
    x: float
    y: float
    output: str = "audience"


@dataclass(frozen=True)
class ViewSize:
    """The size in device pixels (CSS size times ``devicePixelRatio``) a
    view shows the picture of ``output`` at. The port renders that
    Output's pictures at the largest size any view asked for, up to
    :data:`MAX_WIDTH`, so the browser never enlarges them."""

    width: int
    height: int
    output: str = "audience"


MAX_WIDTH = 3840
"""The widest picture the port renders (4K), however large a view is."""


@dataclass(frozen=True)
class Play:
    """Play from where the picture shows (the Player)."""


@dataclass(frozen=True)
class Pause:
    """Pause; the viewer may try the slide out (an Excursion)."""


@dataclass(frozen=True)
class Seek:
    """Show ``time`` seconds (the Player, the dope sheet)."""

    time: float


# -- down ----------------------------------------------------------------------

FRAME = 0x02
"""The first byte of a binary :class:`Frame`."""
SCENE_UPDATE = 0x01
"""The first byte of a binary :class:`SceneUpdate`."""


@dataclass(frozen=True)
class Frame:
    """The picture of ``output``, JPEG bytes; empty when the Output shows
    nothing (the presenter's next slide after the last one).

    As one binary message (mirrored in static/drawing.js, ``readFrame``)::

        kind      u8              FRAME
        output    u8 length, then that many bytes of UTF-8
        image     the rest: JPEG bytes (none: nothing shown)
    """

    output: str
    image: bytes

    def to_bytes(self) -> bytes:
        name = self.output.encode()
        return bytes([FRAME, len(name)]) + name + self.image

    @classmethod
    def from_bytes(cls, data: bytes) -> Frame:
        reader = _Reader(data)
        if reader.u8() != FRAME:
            raise ValueError("not a Frame")
        output = reader.take(reader.u8()).decode()
        return cls(output, data[reader.at :])


@dataclass(frozen=True)
class SceneView:
    """One view of a :class:`SceneUpdate`: its settings (``encode_view``),
    empty when they are the same as in the stream's last update, and the
    next encoded Update of its scene (``Resolver.encode``)."""

    view: bytes
    update: bytes


@dataclass(frozen=True)
class SceneUpdate:
    """For a view that draws itself, instead of a picture: the next update
    of ``output``'s stream, one :class:`SceneView` per view of the frame,
    drawn over each other lowest first. ``start``: a new stream (a new
    slide visit, a back, a reload, a new view); the view forgets the old.

    As one binary message (mirrored in static/drawing.js, ``readSceneUpdate``),
    little-endian::

        kind      u8              SCENE_UPDATE
        output    u8 length, then that many bytes of UTF-8
        start     u8              0 or 1
        views     u8              how many SceneViews follow
        per view: view    u32 length, then the bytes (0: unchanged)
                  update  u32 length, then the bytes
    """

    output: str
    start: bool
    views: tuple[SceneView, ...]

    def to_bytes(self) -> bytes:
        name = self.output.encode()
        parts = [bytes([SCENE_UPDATE, len(name)]), name, bytes([self.start, len(self.views)])]
        for view in self.views:
            parts += [struct.pack("<I", len(view.view)), view.view, struct.pack("<I", len(view.update)), view.update]
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> SceneUpdate:
        reader = _Reader(data)
        if reader.u8() != SCENE_UPDATE:
            raise ValueError("not a SceneUpdate")
        output = reader.take(reader.u8()).decode()
        start = bool(reader.u8())
        views = tuple(SceneView(reader.take(reader.u32()), reader.take(reader.u32())) for _ in range(reader.u8()))
        return cls(output, start, views)


class _Reader:
    """Reads a binary message's fields in order."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        self.at += n
        return self.data[self.at - n : self.at]

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]


@dataclass(frozen=True)
class Changed:
    """Plain data for the view's shell (a Service's ``state()``)."""

    state: dict[str, Any]


@dataclass(frozen=True)
class LogGrown:
    """Events added since the last LogGrown (a Performance's, while presenting)."""

    events: list[dict[str, Any]] = field(default_factory=list)


BINARY = (Frame, SceneUpdate)
"""The messages that travel as bytes."""


# -- wire ------------------------------------------------------------------------


@dataclass(frozen=True)
class Wire:
    """The JSON form of the text messages: each message as
    ``{"type": <class name>, <fields>}``. A Service with messages of its
    own extends the common one (:meth:`with_messages`), with a function
    per class where a field is not plain JSON."""

    messages: dict[str, type] = field(default_factory=dict)
    to_json: dict[type, Callable[[Any], dict[str, Any]]] = field(default_factory=dict)
    from_json: dict[type, Callable[[dict[str, Any]], dict[str, Any]]] = field(default_factory=dict)

    def with_messages(
        self,
        classes: Iterable[type],
        to_json: dict[type, Callable[[Any], dict[str, Any]]] | None = None,
        from_json: dict[type, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    ) -> Wire:
        """This wire with ``classes`` added."""
        return Wire(
            {**self.messages, **{cls.__name__: cls for cls in classes}},
            {**self.to_json, **(to_json or {})},
            {**self.from_json, **(from_json or {})},
        )

    def encode(self, message: Any) -> str:
        """A text message as JSON."""
        convert = self.to_json.get(type(message))
        fields = convert(message) if convert else dataclasses.asdict(message)
        return json.dumps({"type": type(message).__name__, **fields})

    def decode(self, text: str) -> Any:
        """The message in ``text``; ValueError if it is not one this wire knows."""
        data = json.loads(text)
        cls = self.messages.get(data.pop("type", None)) if isinstance(data, dict) else None
        if cls is None:
            raise ValueError(f"not a message: {text[:80]!r}")
        convert = self.from_json.get(cls)
        return cls(**(convert(data) if convert else data))


WIRE = Wire().with_messages((Next, Back, Input, Pointer, ViewSize, Play, Pause, Seek, Changed, LogGrown))
"""The messages every Service understands or the port sends."""


__all__ = [
    "BINARY",
    "Back",
    "Changed",
    "FRAME",
    "Frame",
    "Input",
    "LogGrown",
    "MAX_WIDTH",
    "Next",
    "Pause",
    "Play",
    "Pointer",
    "SCENE_UPDATE",
    "SceneUpdate",
    "SceneView",
    "Seek",
    "ViewSize",
    "WIRE",
    "Wire",
]
