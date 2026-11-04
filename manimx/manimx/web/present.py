"""Presenting a deck from the Local app: the port over a WebSocket.

    python -m manimx.web.present manimx.examples.slide_deck:Deck

opens the audience view in the browser; ``/presenter`` is the presenter
view (current and next slide, speaker notes, timer) on the same port. Arrow keys, space, page keys and
a click go forward or back; F (or the button) toggles full screen.

The server is the standard library's HTTP server: ``GET /`` serves
``static/audience.html`` and ``GET /port`` upgrades to a WebSocket
(RFC 6455, https://www.rfc-editor.org/rfc/rfc6455) that is a
:class:`WebSocketAdapter` on the :class:`PresentationPort`. A thread
ticks the port on a :class:`WallClock` at ``FPS``.

Decisions:

* **No WebSocket library.** The views only need text and binary messages
  without extensions, about a hundred lines of framing; the Local app
  stays a plain pip install.
* **Frames as binary messages**, everything else as JSON text
  (:func:`~.port.encode`), so a picture needs no base64.
* **Slow views drop frames.** Each connection sends from its own queue
  that keeps only the newest Frame, so a slow browser lags by one
  picture, never by a backlog. A SceneUpdate is never dropped: its
  stream needs every update.
* **A view that draws says so in the WebSocket's URL** (``/port?draws=1``),
  so its adapter is a drawing one before the port greets it. The server
  also serves what such a view loads: ``/drawing.js``, the WebAssembly
  package under ``/pkg/`` (built by wasm-pack into static/pkg, see
  core/README.md) and ``/look`` (the background, MSAA samples and the
  project's effects, ``encode_effects``, a renderer is created with). Without the package the import fails and
  the views show pictures.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import importlib
import json
import queue
import socket
import struct
import sys
import threading
import time
import webbrowser
from functools import partial
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import TYPE_CHECKING, Any

from ..animation.presentation import Presentation
from ..animation.runner import WallClock
from ..animation.scene import Scene
from ..drivers.core_pipeline import encode_effects
from ..renderer.config import RenderConfig
from .port import Frame, PresentationPort, SceneUpdate, decode, encode

if TYPE_CHECKING:
    from ..project import Project

FPS = 60.0
"""Ticks per second: the runner's own grid, so every tick can show a new picture
(a picture costs about 4 ms at 1920 wide, 7 ms at 2560, mostly the JPEG)."""
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455 section 1.3


class WebSocketAdapter:
    """One browser view on the port (see the module docs)."""

    def __init__(self, port: PresentationPort, connection: socket.socket, wire: tuple[Any, Any] = (encode, decode), draws: bool = False) -> None:
        self.port = port
        self.connection = connection
        self.draws = draws
        """The view draws the slides itself (``/port?draws=1``): SceneUpdates, no pictures."""
        self.encode, self.decode = wire  # the dope sheet has its own messages
        self._out: queue.Queue[Any] = queue.Queue()
        self._closed = threading.Event()

    def deliver(self, message: Any) -> None:
        if isinstance(message, Frame):  # keep only the newest picture waiting
            kept = []
            while True:
                try:
                    waiting = self._out.get_nowait()
                except queue.Empty:
                    break
                if not isinstance(waiting, Frame):
                    kept.append(waiting)
            for waiting in kept:
                self._out.put(waiting)
        self._out.put(message)

    def run(self) -> None:
        """Send on a thread, receive on this one, until the view goes."""
        threading.Thread(target=self._send_loop, name="audience view out", daemon=True).start()
        self.port.attach(self)
        try:
            while True:
                text = _read_message(self.connection)
                if text is None:
                    break
                try:
                    self.port.receive(self.decode(text))
                except (ValueError, TypeError) as error:
                    print(f"manimx present: ignored a message: {error}")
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
                if isinstance(message, Frame):
                    _write_frame(self.connection, 0x2, message.image)
                elif isinstance(message, SceneUpdate):
                    _write_frame(self.connection, 0x2, message.to_bytes())
                else:
                    _write_frame(self.connection, 0x1, self.encode(message).encode())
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


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    pages = {"/": "audience.html", "/audience": "audience.html", "/presenter": "presenter.html", "/player": "player.html"}
    wire: tuple[Any, Any] = (encode, decode)
    scripts = {"/drawing.js"}
    kinds = {".js": "text/javascript; charset=utf-8", ".wasm": "application/wasm"}

    def __init__(self, *args: Any, port: PresentationPort, **kwargs: Any) -> None:
        self.port = port
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        if self.path.split("?")[0] == "/port":
            self._upgrade()
            return
        path = self.path.split("?")[0]
        kind = "text/html; charset=utf-8"
        if path == "/audio.wav":  # a PlayerPort's recorded audio
            wav = getattr(self.port, "audio_wav", lambda: None)()
            if wav is None:
                self.send_error(404)
                return
            body, kind = wav, "audio/wav"
        elif path == "/look":  # what a drawing view's renderer is created with
            config = self.port.config
            effects = base64.b64encode(encode_effects(tuple(self.port.effects))).decode()
            body = json.dumps({"background": list(config.background_rgba), "samples": config.msaa_samples, "effects": effects}).encode()
            kind = "application/json"
        elif path in self.scripts or path.startswith("/pkg/"):  # the drawing views' code, the WebAssembly package
            name = path.lstrip("/")
            file = resources.files("manimx.web").joinpath(f"static/{name}")
            if ".." in name or not file.is_file():
                self.send_error(404)
                return
            body, kind = file.read_bytes(), self.kinds.get(Path(name).suffix, "application/octet-stream")
        else:
            page = self.pages.get(path)
            if page is None:
                self.send_error(404)
                return
            body = resources.files("manimx.web").joinpath(f"static/{page}").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _upgrade(self) -> None:
        """The server's opening handshake: 101 Switching Protocols with
        Sec-WebSocket-Accept = base64(SHA-1(key + GUID)) (RFC 6455 section
        4.2.2, https://www.rfc-editor.org/rfc/rfc6455#section-4.2.2)."""
        key = self.headers.get("Sec-WebSocket-Key")
        if not key:
            self.send_error(400, "expected a WebSocket")
            return
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        draws = "draws=1" in self.path.partition("?")[2].split("&")
        WebSocketAdapter(self.port, self.connection, type(self).wire, draws=draws).run()
        self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server's signature
        pass


def serve(port: PresentationPort, host: str = "127.0.0.1", number: int = 0) -> ThreadingHTTPServer:
    """Serve the audience view for ``port`` and tick it; returns the started server."""
    server = ThreadingHTTPServer((host, number), partial(_Handler, port=port))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="audience view server", daemon=True).start()

    def tick() -> None:
        # Sleep only what is left of the tick: a live part spends most of
        # it drawing, and sleeping a whole tick after that halved the rate.
        # A tick that runs over starts the next one at once, never a burst.
        due = time.monotonic()
        while True:
            port.tick()
            due = max(due + 1.0 / FPS, time.monotonic())
            time.sleep(max(0.0, due - time.monotonic()))

    threading.Thread(target=tick, name="presentation clock", daemon=True).start()
    return server


def launch_settings(project: Path | None, width: int | None) -> tuple[Project | None, RenderConfig, tuple]:
    """The project in folder ``project`` (None: none), and the picture
    settings of a live view: the project's (as a preview renders them,
    see ``Project.preview_settings``) or the defaults, ``width`` wide
    (default: the project's width, else 1280) and 16:9."""
    from ..project import Project

    found = Project.load(project) if project is not None else None
    config, effects = RenderConfig(pixel_width=1280, pixel_height=720), ()
    if found is not None:
        settings = found.preview_settings()
        config, effects = settings.render_config(), settings.effects_chain()
        if str(found.root) not in sys.path:  # a recorded deck's module:Name is imported from the project
            sys.path.insert(0, str(found.root))
    w = width or config.pixel_width
    return found, dataclasses.replace(config, pixel_width=w, pixel_height=round(w * 9 / 16)), effects


def make_port(target: str, project: Path | None = None, width: int | None = None, clock: Any = None) -> PresentationPort:
    """The port of ``target`` (a project's presentation or scene by name,
    or ``module:Name``) with the project's settings."""
    found, config, effects = launch_settings(project, width)
    return PresentationPort(_load(target, found), clock=clock or WallClock(), config=config, effects=effects)


def _load(target: str, project: Project | None = None) -> type[Presentation]:
    """``target`` as a Presentation: a project's presentation or scene by
    name, or ``module:Name`` (imported from the project's folder when
    there is a project). A plain Scene becomes a deck of one slide, so a
    single scene (a game) runs on its own the same way."""
    from ..project import ProjectError

    if ":" not in target and project is not None:
        if target in project.presentations:
            return project.presentation_class(target)
        if target in project.scenes:
            deck: Any = project.scene_class(target)
        else:
            known = ", ".join([*project.presentations, *project.scenes]) or "none"
            raise ProjectError(f"the project has no presentation or scene named {target!r}", hint=f"known: {known}")
    else:
        module, _, name = target.partition(":")
        loaded = project.import_module(module) if project is not None else importlib.import_module(module)
        deck = getattr(loaded, name or "Deck")
    if isinstance(deck, type) and issubclass(deck, Presentation):
        return deck
    if not (isinstance(deck, type) and issubclass(deck, Scene)):
        raise SystemExit(f"{target} is neither a Presentation nor a Scene")
    scene = deck

    class Single(Presentation):
        def construct(self) -> list[Scene]:
            return [scene()]

    Single.__name__ = Single.__qualname__ = scene.__name__
    return Single


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m manimx.web.present", description="Present a deck in the browser.")
    parser.add_argument("deck", help="module:Presentation or module:Scene, e.g. manimx.examples.slide_deck:Deck")
    parser.add_argument("--port", type=int, default=8765, help="the page's port (0: any free one)")
    parser.add_argument("--width", type=int, help="picture width in pixels (16:9); default: the project's, else 1280")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--record", metavar="PATH", help="record a Performance (with microphone audio) to PATH")
    parser.add_argument("--project", type=Path, help="the project folder: its settings, and its decks and scenes by name")
    parser.add_argument("--no-reload", action="store_true", help="do not rebuild the slide when a project file is saved")
    args = parser.parse_args(argv)
    port = make_port(args.deck, args.project, args.width)
    if args.project is not None and not args.no_reload:
        from .reload import PresentationReloader

        PresentationReloader(port, args.project, args.deck).start()  # a daemon thread: ends with the process
    recorder = None
    if args.record:
        from ..animation.performance import Microphone, PerformanceRecorder

        recorder = PerformanceRecorder(port.runner, Microphone())
    server = serve(port, number=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Presenting at {url}  (Ctrl+C ends)")
    print(f"Your presenter view (notes, next slide, timer): {url}presenter")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
        if recorder is not None:
            recorder.stop().save(args.record)
            print(f"Performance saved to {args.record}")


if __name__ == "__main__":
    main()
