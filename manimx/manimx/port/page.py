"""The Browser app's host: a port running inside the web page (ADR-0001).

    host = PageHost(lambda clock: PlayerService(performance, clock=clock), post)
    host.receive(text)          # an up-message from the view, wire text
    host.advance(now)           # once per requestAnimationFrame (ADR-0002)

``post`` gets each down-message in the same wire form the WebSocket
adapter sends: a picture or a scene update as its bytes, everything else
as JSON text. In Pyodide, ``post`` puts it on a ``BroadcastChannel``, and
the unchanged view (views/player.html, opened with ``?channel=NAME``)
reads it there as it would read a socket.

Decisions:

* **The page's frame loop is the clock.** The Service gets a
  :class:`~manimx.playback.runner.VirtualClock` that only
  :meth:`advance` moves; nothing waits or suspends, so neither greenlet
  nor JSPI is needed.
* **The view draws itself.** In the page there is no native renderer, so
  the port gets :class:`~.port.NoPictures` and its view is a drawing one.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from ..playback.runner import VirtualClock
from .messages import BINARY, WIRE, Wire
from .port import NoPictures, Pictures, Port, Service


class PageHost:
    """A port in the page, attached to one view through ``post``."""

    def __init__(
        self,
        make_service: Callable[[VirtualClock], Service] | None,
        post: Callable[[str | bytes], None],
        pictures: Pictures | None = None,
        wire: Wire = WIRE,
        port: Port | None = None,
    ) -> None:
        """Makes a port for the Service ``make_service`` returns, or
        attaches to ``port``, one made elsewhere (the editor's Preview)."""
        self.clock = VirtualClock()
        self.post = post
        self.wire = wire
        self.draws = pictures is None
        if port is None:
            assert make_service is not None
            port = Port(make_service(self.clock), pictures or NoPictures())
        self.port = port
        self.port.attach(self)

    def deliver(self, message: Any) -> None:
        self.post(message.to_bytes() if isinstance(message, BINARY) else self.wire.encode(message))

    def receive(self, text: str) -> None:
        """An up-message from the view; ``ViewOpened`` (the view's page has
        just loaded and missed the greeting) greets it again."""
        if json.loads(text).get("type") == "ViewOpened":
            self.port.detach(self)
            self.port.attach(self)
            return
        self.port.receive(self.wire.decode(text))

    def advance(self, now: float) -> None:
        self.clock.time = float(now)
        self.port.tick()


__all__ = ["PageHost"]
