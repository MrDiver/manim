"""The Browser app's host: a port running inside the web page (ADR-0001).

    host = PageHost(lambda clock: PlayerPort(performance, clock=clock), post)
    host.receive(text)          # an up-message from the view, wire text
    host.advance(now)           # once per requestAnimationFrame (ADR-0002)

``post`` gets each down-message in the same wire form the WebSocket
adapter sends (:func:`.port.encode`): a :class:`~.port.Frame` as its JPEG
bytes, everything else as JSON text. In Pyodide, ``post`` puts it on a
``BroadcastChannel``, and the unchanged view (``static/player.html``,
opened with ``?channel=NAME``) reads it there as it would read a socket.

Decisions:

* **The page's frame loop is the clock.** The port gets a
  :class:`~.animation.runner.VirtualClock` that only :meth:`advance`
  moves; nothing waits or suspends, so neither greenlet nor JSPI is needed.
* **No lock games, no threads:** the page is single-threaded, so the
  host calls the port directly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..animation.runner import VirtualClock
from .port import Frame, decode, encode


class PageHost:
    """A port in the page, attached to one view through ``post``."""

    draws = False
    """The Browser app's view shows pictures (its port runs in Pyodide)."""

    def __init__(self, make_port: Callable[[VirtualClock], Any], post: Callable[[str | bytes], None]) -> None:
        self.clock = VirtualClock()
        self.post = post
        self.port = make_port(self.clock)
        self.port.attach(self)

    def deliver(self, message: Any) -> None:
        self.post(message.image if isinstance(message, Frame) else encode(message))

    def receive(self, text: str) -> None:
        self.port.receive(decode(text))

    def advance(self, now: float) -> None:
        self.clock.time = float(now)
        self.port.tick()


__all__ = ["PageHost"]
