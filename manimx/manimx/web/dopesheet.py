"""The dope sheet: hand-set keys of one scene, edited live through a port.

    python -m manimx.web.dopesheet manimx.examples.bouncing:Bouncing [project folder]

opens a page that lists the scene's nodes by NodeKey with the keys set by
hand (the edit layer, ``edits/<Scene>.json``). Dragging a key, adding or
deleting one sends :class:`~manimx.animation.edit_layer.SetKeys` up; the
port runs it on the :class:`EditLayer`, saves the sidecar, prepares the
scene again with the layer applied and sends down a :class:`Frame` and a
:class:`Changed`, so the preview follows every edit at once.

Up: ``SetKeys``, ``RemoveCurve``, :class:`Undo`, :class:`Redo`,
:class:`Seek`, :class:`Reattach`. Down: ``Frame`` and ``Changed`` from
:mod:`.port`. The wire form is :func:`encode` / :func:`decode`.

Decisions:

* **The new port, not the editor server** (ADR-0001: every view reaches
  the runtime through a port). The editor server's ProjectEditor works on
  Python source and long-polls; the edit layer never touches source, so
  it gets its own port with the same Frame/Changed messages and the same
  WebSocket framing as the audience view (:mod:`.present`).
* **Its own port class.** :class:`~.port.PresentationPort` drives a
  PresentationRunner; a dope sheet scrubs one PreparedScene. Both share
  the adapter contract (``attach``/``receive``/``detach``), so
  :class:`~.present.WebSocketAdapter` and :class:`~.port.InProcessAdapter`
  serve both.
* **Undo is a stack of inverses** from :meth:`EditLayer.run`; one user
  action (a Reattach is a RemoveCurve plus a SetKeys) is one step.
* **Every edit prepares the scene again.** That is the live timeline's
  truth (orphans included); a few-second scene prepares in milliseconds.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import io
import json
import math
import threading
import webbrowser
from dataclasses import dataclass
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from ..animation.edit_layer import EditCurve, EditLayer, NodeKey, RemoveCurve, SetKeys, apply_edit_layer, node_keys
from ..animation.scene import Scene
from ..animation.signals.signal import RootSignal
from ..animation.signals.signal_tracks import Change
from ..drivers.stills import StillRenderer
from ..renderer.config import RenderConfig
from .port import Adapter, Changed, Frame
from .present import _Handler

# -- up, besides SetKeys and RemoveCurve ------------------------------------------


@dataclass(frozen=True)
class Undo:
    """Take back the last edit."""


@dataclass(frozen=True)
class Redo:
    """Do the last undone edit again."""


@dataclass(frozen=True)
class Seek:
    """Show the scene at ``time`` seconds."""

    time: float


@dataclass(frozen=True)
class Reattach:
    """Move an orphan's keys onto another node and field."""

    node: str
    field: str
    to_node: str
    to_field: str


UP = {cls.__name__: cls for cls in (SetKeys, RemoveCurve, Undo, Redo, Seek, Reattach)}


def encode(message: Any) -> str:
    data = dataclasses.asdict(message)
    if isinstance(message, SetKeys):
        data["keys"], data["mode"] = [list(k) for k in message.keys], message.mode.value
    if isinstance(message, Changed):
        data = {"state": message.state}
    return json.dumps({"type": type(message).__name__, **data})


def decode(text: str) -> Any:
    data = json.loads(text)
    cls = UP.get(data.pop("type", None)) if isinstance(data, dict) else None
    if cls is None:
        raise ValueError(f"not a dope sheet message: {text[:80]!r}")
    if cls is SetKeys:
        data["keys"] = tuple((float(t), float(v)) for t, v in data["keys"])
        data["mode"] = Change(data.get("mode", "absolute"))
    return cls(**data)


def _curve(curve: EditCurve, with_node: bool = False) -> dict[str, Any]:
    data = {"field": curve.field, "mode": curve.mode.value, "keys": [list(k) for k in curve.keys]}
    return {"node": curve.node, **data} if with_node else data


class DopeSheetPort:
    """One scene and its edit layer behind the port (see the module docs)."""

    def __init__(self, scene: type[Scene], folder: Path, config: RenderConfig | None = None) -> None:
        self.scene = scene
        self.folder = Path(folder)
        self.layer = EditLayer.load(self.folder, scene.__name__)
        self.config = config or RenderConfig(pixel_width=960, pixel_height=540)
        self.time = 0.0
        self._undo: list[list[SetKeys | RemoveCurve]] = []
        self._redo: list[list[SetKeys | RemoveCurve]] = []
        self._renderer = StillRenderer(keep=1)
        self._adapters: list[Adapter] = []
        self._lock = threading.RLock()
        self._prepare()

    def attach(self, adapter: Adapter) -> None:
        with self._lock:
            self._adapters.append(adapter)
            adapter.deliver(Frame(self._picture()))
            adapter.deliver(Changed(self._state()))

    def detach(self, adapter: Adapter) -> None:
        with self._lock:
            if adapter in self._adapters:
                self._adapters.remove(adapter)

    def receive(self, message: Any) -> None:
        with self._lock:
            match message:
                case Seek():
                    self.time = min(max(0.0, float(message.time)), self.prepared.duration)
                case SetKeys() | RemoveCurve():
                    self._edit([message])
                case Reattach():
                    old = next((c for c in self.layer.curves if (c.node, c.field) == (message.node, message.field)), None)
                    if old is None:
                        return
                    self._edit([RemoveCurve(old.node, old.field), SetKeys(message.to_node, message.to_field, tuple(old.keys), old.mode)])
                case Undo() if self._undo:
                    self._redo.append(self._run(self._undo.pop()))
                case Redo() if self._redo:
                    self._undo.append(self._run(self._redo.pop()))
                case Undo() | Redo():
                    return
                case _:
                    raise ValueError(f"not an up-message: {message!r}")
            self._publish()

    # -- inside ---------------------------------------------------------------

    def _edit(self, commands: list[SetKeys | RemoveCurve]) -> None:
        self._undo.append(self._run(commands))
        self._redo.clear()

    def _run(self, commands: list[SetKeys | RemoveCurve]) -> list[SetKeys | RemoveCurve]:
        """Run ``commands``, autosave, prepare again; returns their undo."""
        inverses = [self.layer.run(command) for command in commands]
        self.layer.save(self.folder)
        self._prepare()
        return inverses[::-1]

    def _prepare(self) -> None:
        self.prepared = self.scene().prepare()
        self.orphans = apply_edit_layer(self.prepared, self.layer)

    def _publish(self) -> None:
        messages = [Frame(self._picture()), Changed(self._state())]
        for adapter in list(self._adapters):
            for message in messages:
                adapter.deliver(message)

    def _state(self) -> dict[str, Any]:
        values = self._values()
        rows = []
        for key, fields in values.items():
            curves = [_curve(c) for c in self.layer.curves if c.node == key and c not in self.orphans]
            rows.append({"node": key, "fields": list(fields), "curves": curves})
        return {
            "scene": self.scene.__name__,
            "time": self.time,
            "duration": self.prepared.duration,
            "rows": rows,
            "curves": [_curve(c, True) for c in self.layer.curves if c not in self.orphans],
            "orphans": [_curve(c, True) for c in self.orphans],
            "values": values,
            "can_undo": bool(self._undo),
            "can_redo": bool(self._redo),
            "undo_label": self._undo[-1][0].label if self._undo else "",
        }

    def _values(self) -> dict[NodeKey, dict[str, float]]:
        """Each node's keyable fields (number-valued RootSignals) and their
        values at the shown time, which a new key starts from."""
        self.prepared.evaluate(self.time)
        values: dict[NodeKey, dict[str, float]] = {}
        for key, node in node_keys(self.prepared).items():
            fields = values.setdefault(key, {})
            for name, signal in node.edit_fields():
                value = signal.value
                if isinstance(signal, RootSignal) and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    fields[name] = float(value)
        return values

    def _picture(self) -> bytes:
        pixels = self._renderer.render(self.prepared.frame_at, dataclasses.replace(self.config, time=self.time))
        buffer = io.BytesIO()
        Image.fromarray(pixels, "RGBA").convert("RGB").save(buffer, "JPEG", quality=85)
        return buffer.getvalue()


class _DopeSheetHandler(_Handler):
    """The audience view's handler with the dope sheet's page and messages."""

    pages = {"/": "dopesheet.html"}
    wire = (encode, decode)


def serve(port: DopeSheetPort, host: str = "127.0.0.1", number: int = 0) -> ThreadingHTTPServer:
    """Serve the dope sheet for ``port``; returns the started server."""

    server = ThreadingHTTPServer((host, number), partial(_DopeSheetHandler, port=port))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="dope sheet server", daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m manimx.web.dopesheet", description="Edit a scene's keys by hand.")
    parser.add_argument("scene", help="module:Scene, e.g. manimx.examples.bouncing:Bouncing")
    parser.add_argument("folder", nargs="?", default=".", help="project folder; keys are saved in edits/<Scene>.json")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    module, _, name = args.scene.partition(":")
    scene = getattr(importlib.import_module(module), name)
    server = serve(DopeSheetPort(scene, Path(args.folder)), number=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Dope sheet at {url}  (Ctrl+C ends)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
