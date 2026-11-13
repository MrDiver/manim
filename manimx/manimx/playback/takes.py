"""Input takes: the recorded inputs of one live run of a scene, chosen
like voice takes (spec "Takes", ticket 14).

voice: a script part has at most one chosen ``Take`` (file, offset), the
recording of what was said in one go (``manimx/voice/script.py``).
here:  a scene has :class:`InputTake` s; :attr:`SceneTakes.chosen` names
the one used, the recording of what was done live in one go (a game
played, a widget dragged). The inputs are the take's whole content: a
take is replayed, never stored as frames. A :class:`SceneRunner` on a
:class:`VirtualClock` given the same (tick, name, value) list rebuilds
the same scene.

Storage, next to manimx.json (as scripts/<name>.json is for voice):

    takes/<Scene>.json
    {"chosen": "steered",
     "takes": [{"name": "idle", "tick_rate": 60.0, "end": 9.0, "ends": [312],
                "inputs": [[12, "key:left", true], ...]}, ...]}

Unlike voice (where older takes are only files left in assets/audio/),
all input takes sit in the file: they are small, and keeping them is
what makes choosing between them possible. Keyframes are not takes.

Decisions:

- A take that no longer fits the edited code is reported, not replayed
  silently. A take stores ``ends``, the tick on which each live part
  ended while it was recorded; a replay whose live parts end on other
  ticks (a faster ball, a changed rule) raises :class:`TakeMismatch`.
  A hash of the code was not used: it would refuse every harmless edit.
- A take cut off while a game still runs is closed when it is made: its
  last input is the game's end input (``"<name>:end"``), so the outro
  handlers run on replay and the take replays as it is, with nothing
  added at render time.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .runner import TICK_RATE, Input, SceneRunner, VirtualClock

if TYPE_CHECKING:
    from ..animation.scene import Scene

TAKES_FOLDER = "takes"


class TakeMismatch(Exception):
    """A take whose replay does not go as it went when it was recorded."""


@dataclass(frozen=True)
class InputTake:
    """One recording of a scene's inputs: (tick, name, value) on its tick
    grid, until ``end`` seconds; ``ends`` holds the tick each live part
    ended on while recording."""

    name: str
    inputs: tuple[tuple[int, str, Any], ...]
    end: float
    tick_rate: float = TICK_RATE
    ends: tuple[int, ...] = ()

    @classmethod
    def from_runner(cls, name: str, runner: SceneRunner) -> InputTake:
        """The take of what ``runner`` ran so far; a game still running is
        ended by its end input first."""
        game = runner.live_game
        if game is not None:
            runner.send(Input(game.part.end_event))
            runner.advance(runner.tick * runner.dt)
        return cls(name, tuple(runner.inputs), runner.now, round(1.0 / runner.dt, 9), tuple(runner.ended))


@dataclass(frozen=True)
class SceneTakes:
    """A scene's input takes and which one is used."""

    scene: str
    takes: tuple[InputTake, ...] = field(default=())
    chosen: str | None = None

    def take(self, name: str | None = None) -> InputTake | None:
        """The take ``name`` (default: the chosen one), or None."""
        name = self.chosen if name is None else name
        return next((t for t in self.takes if t.name == name), None)

    def with_take(self, take: InputTake, choose: bool = True) -> SceneTakes:
        """Add ``take`` (replacing one of the same name) and choose it."""
        takes = tuple(t for t in self.takes if t.name != take.name) + (take,)
        return replace(self, takes=takes, chosen=take.name if choose else self.chosen)

    def choose(self, name: str) -> SceneTakes:
        if self.take(name) is None:
            raise KeyError(f"{self.scene} has no take {name!r}")
        return replace(self, chosen=name)

    def save(self, root: Path) -> None:
        path = takes_path(root, self.scene)
        path.parent.mkdir(parents=True, exist_ok=True)
        takes = [
            {"name": t.name, "tick_rate": t.tick_rate, "end": t.end, "ends": list(t.ends), "inputs": [list(i) for i in t.inputs]}
            for t in self.takes
        ]
        path.write_text(json.dumps({"chosen": self.chosen, "takes": takes}, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, root: Path, scene: str) -> SceneTakes:
        """The takes of ``scene`` in project ``root`` (none if it has no file)."""
        path = takes_path(root, scene)
        if not path.exists():
            return cls(scene)
        data = json.loads(path.read_text(encoding="utf-8"))
        takes = tuple(
            InputTake(
                t["name"], tuple((int(k), str(n), v) for k, n, v in t["inputs"]), float(t["end"]),
                float(t["tick_rate"]), tuple(int(k) for k in t.get("ends", ())),
            )  # fmt: skip
            for t in data["takes"]
        )
        return cls(scene, takes, data.get("chosen"))


def takes_path(root: Path, scene: str) -> Path:
    return Path(root) / TAKES_FOLDER / f"{scene}.json"


def record(
    scene_class: type[Scene], name: str, until: float,
    player: Callable[[Scene, float], list[Input]] | None = None, step: float = 0.1,
) -> InputTake:  # fmt: skip
    """Record a take from code: every ``step`` seconds ``player(scene, t)``
    returns the inputs sent at t (a bot, or a fixed list). Stops at
    ``until`` or once the scene's live parts have all ended."""
    runner = SceneRunner(scene_class(), VirtualClock())
    parts = len(runner.live_parts)
    t = 0.0
    while t < until - 1e-9 and len(runner.ended) < parts:
        t = round(t + step, 9)
        runner.advance(to=t)
        for item in player(runner.scene, t) if player else ():
            runner.send(item)
    return InputTake.from_runner(name, runner)


def render_take(scene_class: type[Scene], take: InputTake | None) -> SceneRunner:
    """The scene with ``take`` replayed on a virtual clock: an interactive
    scene as an offline :class:`PreparedScene` (no take: the static
    scene). Raises :class:`TakeMismatch` if the scene's live parts end
    on other ticks than when the take was recorded."""
    if take is None:
        runner = SceneRunner(scene_class(), VirtualClock())
        runner.advance(to=0.0)
        return runner
    runner = SceneRunner(scene_class(), VirtualClock(), tick_rate=take.tick_rate)
    for tick, name, value in take.inputs:
        runner.send(Input(name, value), tick)
    runner.advance(to=take.end)
    if tuple(runner.ended) != take.ends:
        raise TakeMismatch(
            f"the take {take.name!r} no longer fits {scene_class.__name__}: its games ended on ticks "
            f"{list(take.ends)} when it was recorded, now on {runner.ended}. Record it again or choose another take."
        )
    return runner


__all__ = ["TAKES_FOLDER", "InputTake", "SceneTakes", "TakeMismatch", "record", "render_take", "takes_path"]
