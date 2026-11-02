"""Prototype: an edit layer of hand-set keyframes over a PreparedScene.

New names (all prototype-only, see FINDINGS.md):

* ``node_keys(prepared)``  -> {NodeKey: Node}, the stable identity of nodes
  across re-runs of construct().
* ``EditCurve``            -> keyframes on one signal of one node.
* ``EditLayer``            -> all EditCurves of one scene (a sidecar file).
* ``EditedKeys``           -> the Contributor placed on the SignalTrack.
* ``apply_edit_layer``     -> splices the curves into the tracks.

NodeKey rule: an explicit ``name`` given in code wins; otherwise
``<Class>#<n>``, n counting nodes of that class in the order the scene
holds them (roots in add order, then each root's family). The camera is
``camera``. Never uid, never id().
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from manimx.animation import PreparedScene
from manimx.animation.nodes.node import Node
from manimx.animation.signals.contributions import Keyframes
from manimx.animation.signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear

CAMERA_KEY = "camera"


def _has_explicit_name(node: Node) -> bool:
    return re.fullmatch(rf"{type(node).__name__.lower()}-{node.uid}", node.name) is None


def node_keys(prepared: PreparedScene) -> dict[str, Node]:
    keys: dict[str, Node] = {CAMERA_KEY: prepared.camera}
    counts: dict[str, int] = {}
    seen: set[int] = set()
    for root in prepared.roots:
        for node in root.family():
            if node.uid in seen:
                continue
            seen.add(node.uid)
            if _has_explicit_name(node):
                key = node.name
            else:
                cls = type(node).__name__
                key = f"{cls}#{counts.get(cls, 0)}"
                counts[cls] = counts.get(cls, 0) + 1
            keys.setdefault(key, node)  # repeated names: first wins
    return keys


@dataclass
class EditCurve:
    node: str
    """The NodeKey."""
    field: str
    """A render field name of the node (``position.x``, ``alpha``)."""
    keys: list[tuple[float, float]]
    """(local scene time, value), sorted by time."""
    mode: Change = Change.ABSOLUTE
    """ABSOLUTE overrides; RELATIVE adds an offset to what code does."""

    def value_at(self, t: float) -> float:
        times = [k[0] for k in self.keys]
        i = bisect.bisect_right(times, t)
        if i == 0:
            return self.keys[0][1]
        if i == len(self.keys):
            return self.keys[-1][1]
        (t0, v0), (t1, v1) = self.keys[i - 1], self.keys[i]
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


@dataclass
class EditLayer:
    scene: str
    curves: list[EditCurve] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": 1,
            "scene": self.scene,
            "curves": [{"node": c.node, "field": c.field, "mode": c.mode.value, "keys": c.keys} for c in self.curves],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> EditLayer:
        curves = [EditCurve(c["node"], c["field"], [tuple(k) for k in c["keys"]], Change(c["mode"])) for c in data["curves"]]
        return cls(data["scene"], curves)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: Path) -> EditLayer:
        return cls.from_json(json.loads(path.read_text()))


class EditedKeys:
    """Contributor whose progress is ignored: it reads the curve at the
    scene time it is evaluated at (alpha is linear over the key span)."""

    def __init__(self, curve: EditCurve) -> None:
        self.curve = curve
        self.start = curve.keys[0][0]
        self.duration = curve.keys[-1][0] - self.start

    def contributions(self, alpha: float, start_values: Sequence[Any]) -> Sequence[Any]:
        return [self.curve.value_at(self.start + alpha * self.duration)]

    def planned_contributions(self) -> list[Keyframes]:
        """The same curve as the existing data form, so the core evaluates it."""
        return [Keyframes(self.duration, [t - self.start for t, _ in self.curve.keys], [v for _, v in self.curve.keys])]


def apply_edit_layer(prepared: PreparedScene, layer: EditLayer) -> list[EditCurve]:
    """Splice each curve into its signal's track at its first key's time.
    Returns the orphaned curves (their NodeKey or field no longer exists)."""
    keys = node_keys(prepared)
    tracks = {track.signal.id: track for track in prepared.tracks}
    orphans = []
    for number, curve in enumerate(layer.curves):
        node = keys.get(curve.node)
        signal = dict(node.render_fields()).get(curve.field) if node is not None else None
        if signal is None:
            orphans.append(curve)
            continue
        track = tracks.get(signal.id)
        if track is None:  # code never animates it: the edit layer opens its track
            track = tracks[signal.id] = SignalTrack(signal)
            prepared.tracks.append(track)
        animation = EditedKeys(curve)
        # Merge rule: the edit sits in the fold *by time*: after every code
        # entry that starts at or before its first key, before every code
        # entry that starts later. Code placed later still applies on top.
        position = sum(1 for e in track.entries if e.placement.start <= animation.start)
        before = track.entries[position - 1].placement.order if position else -1
        placement = Placement(animation, animation.start, animation.duration, before + (number + 1) / (len(layer.curves) + 1), linear)
        # (order must be unique scene-wide: plan.py keys contributions by it)  # type: ignore[arg-type]
        entry = Entry(placement, curve.mode, track, 0)
        placement.entries.append(entry)
        track.entries.insert(position, entry)
        prepared.placements.append(placement)
    prepared.refresh()
    return orphans
