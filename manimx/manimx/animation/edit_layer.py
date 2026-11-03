"""The edit layer: keys set by hand on top of what a scene's code does.

Hand edits (a dope sheet, a curve editor, later gizmos) are never written
back to Python. They live in a sidecar file ``edits/<Scene>.json`` next to
``manimx.json`` and are spliced into a :class:`PreparedScene`'s tracks
after every prepare:

    edits = EditLayer.load(project_folder, "Demo")
    undo = edits.run(SetKeys("ball", "position.y", ((1.0, 0.0), (2.0, 2.0))))
    orphans = apply_edit_layer(prepared, edits)
    edits.run(undo)                              # the old keys again

Design decisions:

* **NodeKey, not uid.** A uid changes on every run of ``construct()``, so
  curves name their node by its explicit ``name`` (``Node.named``), else
  ``<Class>#<n>`` counting nodes of that class in the order the scene holds
  them (roots in add order, then each root's family). Cameras are named
  nodes, so a camera's NodeKey is its name (``camera`` for the scene's).
  Fields are a node's ``edit_fields`` (render fields plus undrawn drivers
  such as ``CameraPath.progress``). An index key moves to another node only when a node
  of the same class is inserted before it.
* **Orphans are kept.** A curve whose NodeKey or field no longer resolves is
  returned by :func:`apply_edit_layer` for the UI to show and reattach; it
  stays in the layer and lands again once the node is back.
* **ABSOLUTE curves splice in by time**: after the code entries that start
  at or before the first key, before those that start later, so later code
  still applies on top. **RELATIVE curves go last** on the track: spliced
  by time, any later ABSOLUTE code entry would wipe out their offset.
* **Placement orders stay unique** (plan.py keys contributions by order):
  an ABSOLUTE curve takes a fraction between its neighbour's order and the
  next integer, a RELATIVE one an order above every code placement.
* **Commands are data, run by the layer.** :meth:`EditLayer.run` applies a
  :class:`SetKeys` or :class:`RemoveCurve` and returns its inverse, the
  same contract as the preview page's ``UICommand`` (web/commands.py),
  which is not imported here so animation code does not depend on web.
"""

from __future__ import annotations

import bisect
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .signals.contributions import Keyframes
from .signals.signal import RootSignal
from .signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear

if TYPE_CHECKING:
    from .nodes.node import Node
    from .scene import PreparedScene

NodeKey = str
"""A node's stable name across runs of ``construct()`` (see the module docs)."""

CAMERA_KEY: NodeKey = "camera"
EDITS_FOLDER = "edits"
FORMAT = 1


def node_keys(prepared: PreparedScene) -> dict[NodeKey, Node]:
    """Every node of ``prepared`` by its NodeKey (a repeated name: first wins)."""
    keys: dict[NodeKey, Node] = {camera.name: camera for camera in prepared.cameras}
    keys.setdefault(CAMERA_KEY, prepared.camera)
    counts: dict[str, int] = {}
    seen: set[int] = set()
    for root in prepared.roots:
        for node in root.family():
            if node.uid in seen:
                continue
            seen.add(node.uid)
            if node.named:
                key = node.name
            else:
                cls = type(node).__name__
                key = f"{cls}#{counts.get(cls, 0)}"
                counts[cls] = counts.get(cls, 0) + 1
            keys.setdefault(key, node)
    return keys


@dataclass
class EditCurve:
    """Keys set by hand on one field of one node."""

    node: NodeKey
    field: str
    """A render field name of the node (``position.x``, ``alpha``)."""
    keys: list[tuple[float, float]]
    """(scene time, value), sorted by time; linear in between, held outside."""
    mode: Change = Change.ABSOLUTE
    """ABSOLUTE overrides the code's value; RELATIVE adds an offset to it."""

    def value_at(self, t: float) -> float:
        times = [key[0] for key in self.keys]
        i = bisect.bisect_right(times, t)
        if i == 0:
            return self.keys[0][1]
        if i == len(self.keys):
            return self.keys[-1][1]
        (t0, v0), (t1, v1) = self.keys[i - 1], self.keys[i]
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


@dataclass(frozen=True)
class SetKeys:
    """Give a curve these keys (making the curve if there is none)."""

    node: NodeKey
    field: str
    keys: tuple[tuple[float, float], ...]
    mode: Change = Change.ABSOLUTE

    @property
    def label(self) -> str:
        return f"set keys of {self.node} {self.field}"


@dataclass(frozen=True)
class RemoveCurve:
    """Remove a curve with all its keys."""

    node: NodeKey
    field: str

    @property
    def label(self) -> str:
        return f"remove the curve of {self.node} {self.field}"


@dataclass
class EditLayer:
    """All hand-set curves of one scene: the sidecar ``edits/<Scene>.json``."""

    scene: str
    curves: list[EditCurve] = field(default_factory=list)

    def run(self, command: SetKeys | RemoveCurve) -> SetKeys | RemoveCurve:
        """Apply ``command``; returns the command that undoes it."""
        index = next((i for i, c in enumerate(self.curves) if (c.node, c.field) == (command.node, command.field)), None)
        old = self.curves[index] if index is not None else None
        inverse: SetKeys | RemoveCurve = RemoveCurve(command.node, command.field) if old is None else SetKeys(old.node, old.field, tuple(old.keys), old.mode)
        match command:
            case SetKeys():
                curve = EditCurve(command.node, command.field, sorted(command.keys), command.mode)
                if index is None:
                    self.curves.append(curve)
                else:
                    self.curves[index] = curve
            case RemoveCurve():
                if index is not None:
                    del self.curves[index]
        return inverse

    @staticmethod
    def path(folder: Path, scene: str) -> Path:
        """Where the layer of ``scene`` is kept in the project ``folder``."""
        return Path(folder) / EDITS_FOLDER / f"{scene}.json"

    def to_json(self) -> dict[str, Any]:
        curves = [{"node": c.node, "field": c.field, "mode": c.mode.value, "keys": c.keys} for c in self.curves]
        return {"format": FORMAT, "scene": self.scene, "curves": curves}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> EditLayer:
        curves = [EditCurve(c["node"], c["field"], [tuple(k) for k in c["keys"]], Change(c["mode"])) for c in data["curves"]]
        return cls(data["scene"], curves)

    def save(self, folder: Path) -> None:
        path = self.path(folder, self.scene)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, folder: Path, scene: str) -> EditLayer:
        """The scene's layer, empty when it has no sidecar yet."""
        path = cls.path(folder, scene)
        return cls.from_json(json.loads(path.read_text())) if path.exists() else cls(scene)


class EditedKeys:
    """The Contributor an EditCurve puts on its track: alpha runs linearly
    over the key span, so it reads the curve at the scene time."""

    def __init__(self, curve: EditCurve) -> None:
        self.curve = curve
        self.start = curve.keys[0][0]
        self.duration = curve.keys[-1][0] - self.start

    def contributions(self, alpha: float, start_values: Sequence[Any]) -> Sequence[Any]:
        return [self.curve.value_at(self.start + alpha * self.duration)]

    def planned_contributions(self) -> list[Keyframes]:
        """The curve as the core's Keyframes data form."""
        keys = self.curve.keys if len(self.curve.keys) > 1 else self.curve.keys * 2  # the core samples between two keys
        return [Keyframes(self.duration, [t - self.start for t, _ in keys], [v for _, v in keys])]


def apply_edit_layer(prepared: PreparedScene, layer: EditLayer) -> list[EditCurve]:
    """Splice the layer's curves into ``prepared``'s tracks (see the module
    docs); returns the orphans, whose NodeKey or field no longer resolves."""
    keys = node_keys(prepared)
    tracks = {track.signal.id: track for track in prepared.tracks}
    top = max((placement.order for placement in prepared.placements), default=0)
    count = len(layer.curves)
    orphans = []
    for number, curve in enumerate(layer.curves):
        node = keys.get(curve.node)
        signal = dict(node.edit_fields()).get(curve.field) if node is not None else None
        if not isinstance(signal, RootSignal) or not curve.keys:  # a DerivedSignal is computed, not keyed
            orphans.append(curve)
            continue
        track = tracks.get(signal.id)
        if track is None:  # the code never animates it: the edit layer opens its track
            track = tracks[signal.id] = SignalTrack(signal)
            prepared.tracks.append(track)
        animation = EditedKeys(curve)
        if curve.mode is Change.RELATIVE:
            position = len(track.entries)
            order: float = top + 1 + number
        else:
            position = sum(1 for e in track.entries if e.placement.start <= animation.start)
            before = track.entries[position - 1].placement.order if position else -1
            order = int(before) + (number + 1) / (count + 1)
        placement = Placement(animation, animation.start, animation.duration, order, linear)  # type: ignore[arg-type]
        entry = Entry(placement, curve.mode, track, 0)
        placement.entries.append(entry)
        track.entries.insert(position, entry)
        prepared.placements.append(placement)
    prepared.refresh()
    return orphans


__all__ = ["CAMERA_KEY", "EditCurve", "EditLayer", "EditedKeys", "NodeKey", "RemoveCurve", "SetKeys", "apply_edit_layer", "node_keys"]
