"""Input takes (prototypes/takes): the voice Take model applied to inputs.

voice: a Script has Parts; each Part has (at most) one chosen ``Take``
(file, offset), the recording of what was said in one go.
here:  a Scene has ``InputTake``s; ``SceneTakes.chosen`` names the one
used, the recording of what was done live in one go (a game played, a
slider demo performed). The inputs are the take's whole content, so a
take is replayed, never stored as frames: SceneRunner(VirtualClock)
.replay(take.inputs, take.end) rebuilds the identical Log.

Storage, next to manimx.json (like scripts/<name>.json):

    takes/<Scene>.json
    {"chosen": "steered",
     "takes": [{"name": "idle", "tick_rate": 60.0, "end": 9.0,
                "inputs": [[12, "key:left", true], ...]}, ...]}

Unlike voice (where older takes are only files left in assets/audio/),
all input takes sit in the file: they are small, and keeping them is
what makes choosing between them possible.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from live import Input, SceneRunner, VirtualClock

TAKES_FOLDER = "takes"


@dataclass(frozen=True)
class InputTake:
    """One recording of a scene's inputs: (tick, name, value) on its tick grid, until ``end`` seconds."""

    name: str
    inputs: tuple[tuple[int, str, Any], ...]
    end: float
    tick_rate: float = 60.0


@dataclass(frozen=True)
class SceneTakes:
    """A scene's input takes and which one is used."""

    scene: str
    takes: tuple[InputTake, ...] = field(default=())
    chosen: str | None = None

    def take(self, name: str | None = None) -> InputTake | None:
        name = self.chosen if name is None else name
        return next((t for t in self.takes if t.name == name), None)

    def with_take(self, take: InputTake, choose: bool = True) -> SceneTakes:
        takes = tuple(t for t in self.takes if t.name != take.name) + (take,)
        return replace(self, takes=takes, chosen=take.name if choose else self.chosen)

    def choose(self, name: str) -> SceneTakes:
        if self.take(name) is None:
            raise KeyError(f"{self.scene} has no take {name!r}")
        return replace(self, chosen=name)

    def save(self, root: Path) -> None:
        path = takes_path(root, self.scene)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"chosen": self.chosen, "takes": [
            {"name": t.name, "tick_rate": t.tick_rate, "end": t.end, "inputs": [list(i) for i in t.inputs]} for t in self.takes
        ]}
        path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, root: Path, scene: str) -> SceneTakes:
        path = takes_path(root, scene)
        if not path.exists():
            return cls(scene)
        data = json.loads(path.read_text(encoding="utf-8"))
        takes = tuple(
            InputTake(t["name"], tuple((int(k), str(n), v) for k, n, v in t["inputs"]), float(t["end"]), float(t["tick_rate"]))
            for t in data["takes"]
        )
        return cls(scene, takes, data.get("chosen"))


def takes_path(root: Path, scene: str) -> Path:
    return root / TAKES_FOLDER / f"{scene}.json"


def record(scene_class, name: str, until: float, player: Callable[[Any, float], list[Input]] | None = None,
           step: float = 0.1) -> InputTake:
    """Record a take from code: every ``step`` seconds ``player(scene, t)``
    returns the inputs sent at t (a bot, or a fixed list). Stops at
    ``until`` or when the scene's live part ends."""
    runner = SceneRunner(scene_class(), VirtualClock())
    t = 0.0
    while t < until - 1e-9:
        t = round(t + step, 9)
        runner.advance(to=t)
        if runner.parts and runner.game is None and runner.part_index >= len(runner.parts):
            break
        for item in player(runner.scene, t) if player else ():
            runner.send(item)
    return InputTake(name, tuple(runner.inputs), t, 1.0 / runner.dt)


def render_take(scene_class, take: InputTake | None):
    """The scene's Log with ``take`` replayed on a virtual clock: an
    interactive scene as an offline PreparedScene (no take: static only)."""
    runner = SceneRunner(scene_class(), VirtualClock(), tick_rate=60.0 if take is None else take.tick_rate)
    if take is None:
        runner.advance(to=0.0)
    else:
        runner.replay(list(take.inputs), take.end)
    runner.flush()
    return runner
