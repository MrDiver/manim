"""The dope sheet: hand-set keys of one scene, edited live.

    manimx keys manimx.examples.bouncing:Bouncing [project folder]
    python -m manimx.apps.dopesheet manimx.examples.bouncing:Bouncing [project folder]

opens a page that lists the scene's nodes by NodeKey with the keys set by
hand (the edit layer, ``edits/<Scene>.json``). Dragging a key, adding or
deleting one sends :class:`~manimx.animation.edit_layer.SetKeys` up; the
Service runs it on the :class:`EditLayer`, saves the sidecar and prepares
the scene again with the layer applied, so the preview follows every
edit at once.

Put together from (ADR-0003): the scene's code and its EditLayer
(sources), the PreparedScene scrubbed at any time (drivers), the port
with JPEG pictures, the WebSocket host and views/dopesheet.html.

Up: ``SetKeys``, ``RemoveCurve``, :class:`Undo`, :class:`Redo`,
:class:`Reattach` and the port's :class:`~manimx.port.messages.Seek`.

Decisions:

* **Undo is a stack of inverses** from :meth:`EditLayer.run`; one user
  action (a Reattach is a RemoveCurve plus a SetKeys) is one step.
* **Every edit prepares the scene again.** That is the live timeline's
  truth (orphans included); a few-second scene prepares in milliseconds.
* **Its messages extend the port's wire** (:data:`WIRE`): only SetKeys
  needs converting (its mode is an enum, its keys tuples).
"""

from __future__ import annotations

import argparse
import importlib
import math
import threading
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..animation.edit_layer import EditCurve, EditLayer, NodeKey, RemoveCurve, SetKeys, apply_edit_layer, node_keys
from ..playback.outputs import Output
from ..animation.scene import Scene
from ..animation.signals.signal import RootSignal
from ..animation.signals.signal_tracks import Change
from ..sources.document import DOCUMENT_SUFFIX, NodeSpec, SceneDocument, kinds
from ..port.messages import WIRE as PORT_WIRE
from ..port.messages import Seek
from ..port.port import Port, Shown, StreamKey, Widgets
from ..renderer.config import RenderConfig

PAGES = {"/": "dopesheet.html"}

# -- up, besides SetKeys, RemoveCurve and Seek -------------------------------------


@dataclass(frozen=True)
class Undo:
    """Take back the last edit."""


@dataclass(frozen=True)
class Redo:
    """Do the last undone edit again."""


@dataclass(frozen=True)
class AddNode:
    """A scene document only: add a node of ``kind`` (a class name of
    manimx.sources.document.kinds) named ``name``, made with ``args``."""

    name: str
    kind: str
    args: dict = None  # type: ignore[assignment]


@dataclass(frozen=True)
class RemoveNode:
    """A scene document only: remove the node ``name`` (its keys become orphans)."""

    name: str


@dataclass(frozen=True)
class SetDuration:
    """A scene document only: how long the scene lasts, in seconds."""

    seconds: float


@dataclass(frozen=True)
class Reattach:
    """Move an orphan's keys onto another node and field."""

    node: str
    field: str
    to_node: str
    to_field: str


def _set_keys_to_json(message: SetKeys) -> dict[str, Any]:
    return {"node": message.node, "field": message.field, "keys": [list(k) for k in message.keys], "mode": message.mode.value}


def _set_keys_from_json(data: dict[str, Any]) -> dict[str, Any]:
    return {**data, "keys": tuple((float(t), float(v)) for t, v in data["keys"]), "mode": Change(data.get("mode", "absolute"))}


WIRE = PORT_WIRE.with_messages((SetKeys, RemoveCurve, Undo, Redo, Reattach, AddNode, RemoveNode, SetDuration), {SetKeys: _set_keys_to_json}, {SetKeys: _set_keys_from_json})
"""The port's messages and the dope sheet's own."""


def _curve(curve: EditCurve, with_node: bool = False) -> dict[str, Any]:
    data = {"field": curve.field, "mode": curve.mode.value, "keys": [list(k) for k in curve.keys]}
    return {"node": curve.node, **data} if with_node else data


class DopeSheetService:
    """One scene and its edit layer behind the port (see the module docs)."""

    def __init__(self, scene: type[Scene], folder: Path, config: RenderConfig | None = None, effects: tuple = ()) -> None:
        self.scene = scene
        self.folder = Path(folder)
        self.document = getattr(scene, "document", None)
        """A scene document (manimx.sources): its keys are the layer, saved in its file."""
        self.layer = self.document.keys if self.document is not None else EditLayer.load(self.folder, scene.__name__)
        self.config = config or RenderConfig(pixel_width=960, pixel_height=540)
        self.effects = effects
        self.picture = Output("dopesheet", None, pixel_width=self.config.pixel_width, pixel_height=self.config.pixel_height)
        self.time = 0.0
        self._undo: list[list[SetKeys | RemoveCurve]] = []
        self._redo: list[list[SetKeys | RemoveCurve]] = []
        self._edits = 0
        """Edits so far: each prepares the scene anew, so it starts a new stream."""
        self._prepare()

    def receive(self, message: Any) -> None:
        match message:
            case Seek():
                self.time = min(max(0.0, float(message.time)), self.prepared.duration)
            case SetKeys() | RemoveCurve():
                self._edit([message])
            case Reattach():
                old = next((c for c in self.layer.curves if (c.node, c.field) == (message.node, message.field)), None)
                if old is not None:
                    self._edit([RemoveCurve(old.node, old.field), SetKeys(message.to_node, message.to_field, tuple(old.keys), old.mode)])
            case Undo() if self._undo:
                self._redo.append(self._run(self._undo.pop()))
            case Redo() if self._redo:
                self._undo.append(self._run(self._redo.pop()))
            case Undo() | Redo():
                pass
            case AddNode() | RemoveNode() | SetDuration() if self.document is None:
                raise ValueError("only a scene document's nodes are edited here; a code scene's are in its code")
            case AddNode():
                if any(node.name == message.name for node in self.document.nodes):
                    raise ValueError(f"the scene already has a node named {message.name!r}")
                spec = NodeSpec(message.name, message.kind, dict(message.args or {}))
                spec.make()  # an unknown kind or wrong arguments fail here, before anything changes
                self.document.nodes.append(spec)
                self._save_document()
            case RemoveNode():
                self.document.nodes = [node for node in self.document.nodes if node.name != message.name]
                self._save_document()
            case SetDuration():
                self.document.duration = max(0.1, float(message.seconds))
                self._save_document()
            case _:
                raise ValueError(f"not a message for the dope sheet: {message!r}")

    def tick(self) -> None:
        """Nothing moves on its own: the time is the scrub bar's."""

    def shown(self) -> list[Shown]:
        return [Shown(self.picture, StreamKey(0, self._edits), (self._edits, self.time), self.prepared.frame_at(self.time), self.time)]

    def state(self) -> dict[str, Any]:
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
            "document": None if self.document is None else {"kinds": sorted(kinds()), "nodes": [n.name for n in self.document.nodes], "duration": self.document.duration},
        }

    def events(self) -> list[dict[str, Any]]:
        return []

    def widgets(self, output: str) -> Widgets | None:
        return None

    # -- inside ---------------------------------------------------------------

    def _edit(self, commands: list[SetKeys | RemoveCurve]) -> None:
        self._undo.append(self._run(commands))
        self._redo.clear()

    def _run(self, commands: list[SetKeys | RemoveCurve]) -> list[SetKeys | RemoveCurve]:
        """Run ``commands``, autosave, prepare again; returns their undo."""
        inverses = [self.layer.run(command) for command in commands]
        if self.document is not None:
            self.document.save(self.scene.document_path)  # type: ignore[attr-defined]
        else:
            self.layer.save(self.folder)
        self._prepare()
        return inverses[::-1]

    def _save_document(self) -> None:
        """Save the document's nodes and duration and show them."""
        self.document.save(self.scene.document_path)  # type: ignore[attr-defined]
        self._prepare()

    def _prepare(self) -> None:
        scene = self.scene()
        self.prepared = scene.prepare()
        # A document applies its own keys while it compiles; code gets the sidecar's.
        self.orphans = scene.orphans if self.document is not None else apply_edit_layer(self.prepared, self.layer)
        self._edits += 1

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


def main(argv: list[str] | None = None) -> None:
    from ..drivers.pictures import JpegPictures
    from ..port.websocket import serve

    parser = argparse.ArgumentParser(prog="manimx keys", description="Edit a scene's keys by hand.")
    parser.add_argument("scene", help="module:Scene, e.g. manimx.examples.bouncing:Bouncing")
    parser.add_argument("folder", nargs="?", default=".", help="project folder; keys are saved in edits/<Scene>.json")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.scene.endswith(DOCUMENT_SUFFIX):  # a scene document: its keys are saved in it
        scene = SceneDocument.load(args.scene).scene_class()
        scene.document_path = Path(args.scene)  # type: ignore[attr-defined]
    else:
        module, _, name = args.scene.partition(":")
        scene = getattr(importlib.import_module(module), name)
    port = Port(DopeSheetService(scene, Path(args.folder)), JpegPictures())
    server = serve(port, PAGES, wire=WIRE, number=args.port)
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


__all__ = ["PAGES", "WIRE", "AddNode", "DopeSheetService", "Reattach", "Redo", "RemoveNode", "SetDuration", "Undo"]
