"""The Local app's host: views in a browser, the port over a WebSocket.

    server = serve(port, pages={"/": "audience.html"})

serves the views' pages from manimx/views/ and upgrades ``GET /port`` to
a WebSocket (RFC 6455, https://www.rfc-editor.org/rfc/rfc6455) that is a
:class:`WebSocketAdapter` on ``port``. A thread ticks the port at
:data:`FPS`.

Decisions:

* **No WebSocket library.** The views only need text and binary messages
  without extensions, about a hundred lines of framing; the Local app
  stays a plain pip install.
* **Pictures and updates as binary messages** (``to_bytes``), everything
  else as JSON text (the port's :class:`~.messages.Wire`).
* **Slow views drop pictures** (:class:`LatestPictures`): each
  connection sends from a queue that keeps only the newest Frame per
  Output, so a slow browser lags by one picture, never by a backlog. A
  SceneUpdate is never dropped: its stream needs every update.
* **A view that draws says so in the WebSocket's URL** (``/port?draws=1``),
  so its adapter is a drawing one before the port greets it. The server
  also serves what such a view loads: the views' scripts, the
  WebAssembly package under ``/pkg/`` (built by wasm-pack into
  views/pkg, see core/README.md) and ``/look`` (the background, MSAA
  samples and effects a renderer is created with).
* **An application adds pages and routes**, the port and the framing
  stay the same for all of them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import queue
import socket
import struct
import threading
import time
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import PurePosixPath
from typing import Any

from ..renderer.effects import encode_effects
from .messages import BINARY, WIRE, Frame, Wire
from .port import Port

FPS = 60.0
"""Ticks per second: the runner's own grid, so every tick can show a new picture."""
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455 section 1.3
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".wasm": "application/wasm"}

Route = Callable[[Port], tuple[bytes, str] | None]
"""An extra GET route of an application: the body and its content type,
None for 404 (the Player's ``/audio.wav``)."""


class LatestPictures:
    """A send queue that keeps only the newest Frame of each Output."""

    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()

    def put(self, message: Any) -> None:
        if isinstance(message, Frame):
            kept = []
            while True:
                try:
                    waiting = self._queue.get_nowait()
                except queue.Empty:
                    break
                if not (isinstance(waiting, Frame) and waiting.output == message.output):
                    kept.append(waiting)
            for waiting in kept:
                self._queue.put(waiting)
        self._queue.put(message)

    def get(self) -> Any:
        return self._queue.get()


class WebSocketAdapter:
    """One browser view on the port (see the module docs)."""

    def __init__(self, port: Port, connection: socket.socket, wire: Wire = WIRE, draws: bool = False) -> None:
        self.port = port
        self.connection = connection
        self.wire = wire
        self.draws = draws
        """The view draws itself (``/port?draws=1``): SceneUpdates, no pictures."""
        self._out = LatestPictures()
        self._closed = threading.Event()

    def deliver(self, message: Any) -> None:
        self._out.put(message)

    def run(self) -> None:
        """Send on a thread, receive on this one, until the view goes."""
        threading.Thread(target=self._send_loop, name="view out", daemon=True).start()
        self.port.attach(self)
        try:
            while True:
                text = _read_message(self.connection)
                if text is None:
                    break
                try:
                    self.port.receive(self.wire.decode(text))
                except (ValueError, TypeError) as error:
                    print(f"manimx: ignored a message: {error}")
        finally:
            self.port.detach(self)
            self._closed.set()
            self._out.put(None)

    def _send_loop(self) -> None:
        while not self._closed.is_set():
            message = self._out.get()
            if message is None:
                return
            try:
                if isinstance(message, BINARY):
                    _write_frame(self.connection, 0x2, message.to_bytes())
                else:
                    _write_frame(self.connection, 0x1, self.wire.encode(message).encode())
            except OSError:
                return


def _write_frame(connection: socket.socket, opcode: int, payload: bytes) -> None:
    """One unmasked, unfragmented server frame: FIN + opcode, then the
    7-bit, 16-bit or 64-bit payload length (RFC 6455 section 5.2,
    https://www.rfc-editor.org/rfc/rfc6455#section-5.2)."""
    n = len(payload)
    if n < 126:
        header = struct.pack("!BB", 0x80 | opcode, n)
    elif n < 1 << 16:
        header = struct.pack("!BBH", 0x80 | opcode, 126, n)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, 127, n)
    connection.sendall(header + payload)


def _read_exactly(connection: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = connection.recv(n - len(data))
        if not chunk:
            raise ConnectionError("closed")
        data += chunk
    return data


def _read_message(connection: socket.socket) -> str | None:
    """The next text message from the browser (pings answered); None when it
    closes. Client frames are masked and may be fragmented (RFC 6455
    sections 5.2-5.4, https://www.rfc-editor.org/rfc/rfc6455#section-5.2)."""
    parts: list[bytes] = []
    try:
        while True:
            first, second = _read_exactly(connection, 2)
            opcode, n = first & 0x0F, second & 0x7F
            if n == 126:
                (n,) = struct.unpack("!H", _read_exactly(connection, 2))
            elif n == 127:
                (n,) = struct.unpack("!Q", _read_exactly(connection, 8))
            mask = _read_exactly(connection, 4) if second & 0x80 else b"\0\0\0\0"
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(_read_exactly(connection, n)))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                _write_frame(connection, 0xA, payload)
                continue
            if opcode in (0x0, 0x1, 0x2):
                parts.append(payload)
                if first & 0x80:
                    return b"".join(parts).decode()
    except (ConnectionError, OSError):
        return None


def view_file(name: str) -> bytes | None:
    """The file ``name`` of manimx/views/ (pages, scripts, the WebAssembly
    package); None if there is none or the name leaves the folder."""
    if ".." in PurePosixPath(name).parts:
        return None
    file = resources.files("manimx").joinpath("views", name)
    return file.read_bytes() if file.is_file() else None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, port: Port, pages: dict[str, str], routes: dict[str, Route], wire: Wire, **kwargs: Any) -> None:
        self.port, self.pages, self.routes, self.wire = port, pages, routes, wire
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        path = self.path.split("?")[0]
        if path == "/port":
            self._upgrade()
            return
        found = self._route(path)
        if found is None:
            self.send_error(404)
            return
        body, kind = found
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self, path: str) -> tuple[bytes, str] | None:
        if path in self.routes:
            return self.routes[path](self.port)
        if path == "/look":  # what a drawing view's renderer is created with
            return look(self.port.service), "application/json"
        name = self.pages.get(path) or path.lstrip("/")
        if not (name.endswith(".js") or name.startswith("pkg/") or path in self.pages):
            return None
        body = view_file(name)
        return None if body is None else (body, KINDS.get(PurePosixPath(name).suffix, "application/octet-stream"))

    def _upgrade(self) -> None:
        upgrade(self, self.port, self.wire)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server's signature
        pass


def upgrade(handler: BaseHTTPRequestHandler, port: Port, wire: Wire = WIRE) -> None:
    """Turn ``handler``'s request (``GET /port``, ``?draws=1`` for a view
    that draws) into a view on ``port`` until it closes: the server's
    opening handshake, 101 Switching Protocols with Sec-WebSocket-Accept =
    base64(SHA-1(key + GUID)) (RFC 6455 section 4.2.2,
    https://www.rfc-editor.org/rfc/rfc6455#section-4.2.2). Any HTTP server
    of the standard library can serve a port this way (the editor's)."""
    key = handler.headers.get("Sec-WebSocket-Key")
    if not key:
        handler.send_error(400, "expected a WebSocket")
        return
    accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    handler.send_response(101)
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", accept)
    handler.end_headers()
    handler.wfile.flush()
    draws = "draws=1" in handler.path.partition("?")[2].split("&")
    WebSocketAdapter(port, handler.connection, wire, draws=draws).run()
    handler.close_connection = True


def look(service: Any) -> bytes:
    """``/look``: the background, the MSAA samples and the effects
    (``encode_effects``) a drawing view's renderer is created with, from
    a Service's ``config`` and ``effects``."""
    config = service.config
    effects = base64.b64encode(encode_effects(tuple(service.effects))).decode()
    return json.dumps({"background": list(config.background_rgba), "samples": config.msaa_samples, "effects": effects}).encode()


def serve(
    port: Port,
    pages: dict[str, str],
    routes: dict[str, Route] | None = None,
    wire: Wire = WIRE,
    host: str = "127.0.0.1",
    number: int = 0,
) -> ThreadingHTTPServer:
    """Serve ``pages`` (URL path to a file of manimx/views/) and the port,
    and tick it; returns the started server."""
    handler = partial(_Handler, port=port, pages=pages, routes=routes or {}, wire=wire)
    server = ThreadingHTTPServer((host, number), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="views server", daemon=True).start()

    def tick() -> None:
        # Sleep only what is left of the tick: a live part spends most of
        # it drawing, and sleeping a whole tick after that halved the rate.
        # A tick that runs over starts the next one at once, never a burst.
        due = time.monotonic()
        while True:
            port.tick()
            due = max(due + 1.0 / FPS, time.monotonic())
            time.sleep(max(0.0, due - time.monotonic()))

    threading.Thread(target=tick, name="port clock", daemon=True).start()
    return server


__all__ = ["FPS", "LatestPictures", "Route", "WebSocketAdapter", "look", "serve", "upgrade", "view_file"]
