"""Scene documents: a scene made in a GUI, as data (ADR-0003, step 6).

    document = SceneDocument.load("scenes/title.json")
    Scene = document.scene_class()          # a Scene like any other
    Scene().prepare()

A scene document is a JSON file with the nodes of a scene (each a
userland class by name, with its arguments) and the keys set on their
fields over time. It is compiled by the same compiler as a scene written
in code: its ``construct()`` adds the nodes and waits for the document's
duration, and its keys are spliced into the compiled tracks as the hand
set keys of a code scene are (``EditLayer``, ``apply_edit_layer``). So
every application takes it as it takes code: the editor's timeline, the
renderers, the dope sheet (which edits the same keys), presenting.

Format 1::

    {"format": 1, "name": "Title", "duration": 4.0,
     "nodes": [{"name": "box", "kind": "Square", "args": {"side_length": 2}}],
     "curves": [{"node": "box", "field": "position.x", "mode": "absolute",
                 "keys": [[0.0, -3.0], [2.0, 3.0]]}]}

Decisions:

* **Classes by name from a closed list** (:data:`KINDS`): the node classes
  manimx.userland and manimx.animation export. A document never runs
  code, so one from someone else is safe to open.
* **Keys are an EditLayer.** Its curves name nodes by NodeKey (here the
  node's name) and fields by their render names (``position.x``,
  ``alpha``), linear between keys and held outside: the dope sheet edits
  a document's keys with no new code.
* **Nothing animates but the keys.** A document is a still arrangement
  plus keyed fields; what code does with ``play`` (morphs, writes) is
  for code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..animation.edit_layer import EditCurve, EditLayer, apply_edit_layer
from ..animation.nodes.node import Node
from ..animation.scene import PreparedScene, Scene, SceneCompiler
from ..animation.signals.signal_tracks import Change

FORMAT = 1
DOCUMENT_SUFFIX = ".scene.json"
"""How a scene document's file name ends (the editor watches them as code)."""


def _kinds() -> dict[str, type[Node]]:
    from .. import animation, userland

    found: dict[str, type[Node]] = {}
    for module in (animation, userland):
        for name in getattr(module, "__all__", []):
            value = getattr(module, name, None)
            if isinstance(value, type) and issubclass(value, Node):
                found[name] = value
    return found


KINDS: dict[str, type[Node]] = {}
"""The node classes a document may name (filled on first use)."""


def kinds() -> dict[str, type[Node]]:
    """Every node class a document may name, by its class name."""
    if not KINDS:
        KINDS.update(_kinds())
    return KINDS


@dataclass
class NodeSpec:
    """One node of a document: an instance of ``kind`` made with ``args``,
    named ``name`` (the NodeKey its keys use)."""

    name: str
    kind: str
    args: dict[str, Any] = field(default_factory=dict)

    def make(self) -> Node:
        cls = kinds().get(self.kind)
        if cls is None:
            raise ValueError(f"a scene document cannot make a {self.kind!r}: use one of {', '.join(sorted(kinds()))}")
        node = cls(**self.args)
        node.name, node.named = self.name, True  # its keys find it by this name (a NodeKey)
        return node


@dataclass
class SceneDocument:
    """A scene as data (see the module docs)."""

    name: str
    duration: float = 1.0
    nodes: list[NodeSpec] = field(default_factory=list)
    keys: EditLayer | None = None
    """The keyed fields; their scene is the document's name."""

    def __post_init__(self) -> None:
        if self.keys is None:
            self.keys = EditLayer(self.name)

    def to_json(self) -> dict[str, Any]:
        assert self.keys is not None
        return {
            "format": FORMAT,
            "name": self.name,
            "duration": self.duration,
            "nodes": [{"name": n.name, "kind": n.kind, "args": n.args} for n in self.nodes],
            "curves": self.keys.to_json()["curves"],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SceneDocument:
        if data.get("format") != FORMAT:
            raise ValueError(f"unknown scene document format {data.get('format')!r}")
        curves = [EditCurve(c["node"], c["field"], [tuple(k) for k in c["keys"]], Change(c.get("mode", "absolute"))) for c in data.get("curves", [])]
        nodes = [NodeSpec(n["name"], n["kind"], dict(n.get("args", {}))) for n in data.get("nodes", [])]
        return cls(data["name"], float(data.get("duration", 1.0)), nodes, EditLayer(data["name"], curves))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> SceneDocument:
        return cls.from_json(json.loads(Path(path).read_text()))

    def scene_class(self) -> type[Scene]:
        """A Scene class that builds this document (as it is now)."""
        return document_scene(self)


def document_scene(document: SceneDocument) -> type[Scene]:
    """A Scene class named after ``document``: its nodes, its duration, its keys."""

    class DocumentScene(Scene):
        __doc__ = f"The scene document {document.name!r}."

        def construct(self) -> None:
            for spec in document.nodes:
                self.add(spec.make())
            self.wait(document.duration)

        def _prepare(self) -> tuple[PreparedScene, SceneCompiler]:
            prepared, compiler = super()._prepare()
            assert document.keys is not None
            self.orphans = apply_edit_layer(prepared, document.keys)
            """Curves whose node or field the document no longer has."""
            return prepared, compiler

    DocumentScene.__name__ = DocumentScene.__qualname__ = document.name
    DocumentScene.document = document  # type: ignore[attr-defined]
    return DocumentScene


__all__ = ["DOCUMENT_SUFFIX", "FORMAT", "KINDS", "NodeSpec", "SceneDocument", "document_scene", "kinds"]
