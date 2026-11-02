"""Edit layer (design.md §3.6), ported from prototypes/edit-layer.

Change from the prototype: ABSOLUTE curves are spliced by time (after
code entries starting at or before the first key, before later ones);
RELATIVE curves go LAST on the track, after every code entry. Spliced by
time, a RELATIVE curve was overridden by any later ABSOLUTE code entry
(every RecordedChunk of a game is one), so it did not "add an offset to
what the code does". Orders come from the runner's stride scheme.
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
from manimx.animation.signals.contributions import Keyframes
from manimx.animation.signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear

from .runner import ORDER_STRIDE

CAMERA_KEY = "camera"
NodeKey = str


def _named(node) -> bool:
    return re.fullmatch(rf"{type(node).__name__.lower()}-{node.uid}", node.name) is None


def node_keys(prepared: PreparedScene) -> dict[NodeKey, Any]:
    keys: dict[str, Any] = {CAMERA_KEY: prepared.camera}
    counts: dict[str, int] = {}
    seen: set[int] = set()
    for root in prepared.roots:
        for node in root.family():
            if node.uid in seen:
                continue
            seen.add(node.uid)
            if _named(node):
                key = node.name
            else:
                cls = type(node).__name__
                key = f"{cls}#{counts.get(cls, 0)}"
                counts[cls] = counts.get(cls, 0) + 1
            keys.setdefault(key, node)
    return keys


@dataclass
class EditCurve:
    node: NodeKey
    field: str
    keys: list[tuple[float, float]]
    mode: Change = Change.ABSOLUTE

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

    def to_json(self) -> dict:
        return {"format": 1, "scene": self.scene,
                "curves": [{"node": c.node, "field": c.field, "mode": c.mode.value, "keys": c.keys} for c in self.curves]}

    @classmethod
    def from_json(cls, data: dict) -> EditLayer:
        return cls(data["scene"], [EditCurve(c["node"], c["field"], [tuple(k) for k in c["keys"]], Change(c["mode"])) for c in data["curves"]])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: Path) -> EditLayer:
        return cls.from_json(json.loads(path.read_text()))


class EditedKeys:
    """Contributor reading the curve (also as Keyframes for the core)."""

    def __init__(self, curve: EditCurve) -> None:
        self.curve = curve
        self.start = curve.keys[0][0]
        self.duration = curve.keys[-1][0] - self.start

    def contributions(self, alpha: float, start_values: Sequence[Any]) -> Sequence[Any]:
        return [self.curve.value_at(self.start + alpha * self.duration)]

    def planned_contributions(self) -> list[Keyframes]:
        return [Keyframes(self.duration, [t - self.start for t, _ in self.curve.keys], [v for _, v in self.curve.keys])]


def apply_edit_layer(prepared: PreparedScene, layer: EditLayer) -> list[EditCurve]:
    """Splice the curves in; returns orphans (keys that no longer resolve)."""
    keys = node_keys(prepared)
    tracks = {track.signal.id: track for track in prepared.tracks}
    orphans = []
    top = max((p.order for p in prepared.placements), default=0)
    for number, curve in enumerate(layer.curves):
        node = keys.get(curve.node)
        signal = dict(node.render_fields()).get(curve.field) if node is not None else None
        if signal is None:
            orphans.append(curve)
            continue
        track = tracks.get(signal.id)
        if track is None:
            track = tracks[signal.id] = SignalTrack(signal)
            prepared.tracks.append(track)
        animation = EditedKeys(curve)
        if curve.mode is Change.RELATIVE:
            position = len(track.entries)
            order = top + 1 + number
        else:
            position = sum(1 for e in track.entries if e.placement.start <= animation.start)
            anchor = track.entries[position - 1].placement.order if position else -ORDER_STRIDE
            order = (anchor // ORDER_STRIDE) * ORDER_STRIDE + ORDER_STRIDE - 1 - number  # top of the block
        placement = Placement(animation, animation.start, animation.duration, order, linear)
        entry = Entry(placement, curve.mode, track, 0)
        placement.entries.append(entry)
        track.entries.insert(position, entry)
        prepared.placements.append(placement)
    prepared.placements.sort(key=lambda p: p.order)
    prepared.refresh()
    return orphans
