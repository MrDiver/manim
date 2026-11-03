"""SceneRunner: one scene on a clock (ADR-0002, spec "SceneRunner").

``construct()`` runs once, when the runner is made: the static scene is
compiled into a :class:`PreparedScene`, as ``Scene.prepare`` always did
(``prepare()`` is this runner on a :class:`VirtualClock` with no inputs).
After that the runner only moves forward in time. Inputs sent to it are
stamped to the next tick of a fixed 60 Hz grid, so the list ``inputs``
of (tick, name, value) does not depend on when the host happened to call
``advance``, and sending the same list again gives the same scene.

Handlers, fragments and live parts (what inputs will do) come later; for
now an input is only recorded.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..robjects import RGroup
    from .scene import PreparedScene, Scene

TICK_RATE = 60.0
"""Ticks per second of the runner's grid."""

NEXT = "next"
"""The input that releases the next ``next_click`` hold."""


class Clock(Protocol):
    """Where a runner reads "now" when ``advance`` is not given a time."""

    def now(self) -> float: ...


class VirtualClock:
    """A clock that moves only when the runner advances it (offline
    preparing, tests, replay)."""

    def __init__(self, time: float = 0.0) -> None:
        self.time = float(time)

    def now(self) -> float:
        return self.time


class WallClock:
    """Real seconds since the clock was made (presenting, games)."""

    def __init__(self) -> None:
        self.start = _time.monotonic()

    def now(self) -> float:
        return _time.monotonic() - self.start


@dataclass(frozen=True)
class Input:
    """Something that happened to a running scene: a click, a key, a
    widget's new value. ``name`` says what, ``value`` carries the data."""

    name: str
    value: Any = None


class SceneRunner:
    """Runs ``scene`` on ``clock``: compiles it once, then advances."""

    def __init__(self, scene: Scene, clock: Clock | None = None, tick_rate: float = TICK_RATE) -> None:
        from .scene import _no_cycle_collection

        self.scene = scene
        self.clock = clock if clock is not None else VirtualClock()
        self.dt = 1.0 / tick_rate
        self.tick = 0
        """The next tick to run."""
        self.now = 0.0
        """Global time the runner has advanced to."""
        self.inputs: list[tuple[int, str, Any]] = []
        """Every input that has run, stamped: (tick, name, value)."""
        self._pending: dict[int, list[Input]] = {}
        with _no_cycle_collection():
            self._prepared = scene._prepare()

    @property
    def prepared(self) -> PreparedScene:
        """The scene compiled so far."""
        return self._prepared

    def send(self, item: Input, tick: int | None = None) -> None:
        """Stamp ``item`` to the next tick (or to ``tick``, when replaying)."""
        tick = self.tick if tick is None else tick
        if tick < self.tick:
            raise ValueError(f"tick {tick} has already run (next tick: {self.tick})")
        self._pending.setdefault(tick, []).append(item)

    def advance(self, to: float | None = None) -> None:
        """Move to global time ``to`` (default: the clock's now), running
        every tick up to it."""
        t = self.clock.now() if to is None else float(to)
        if isinstance(self.clock, VirtualClock):
            self.clock.time = max(self.clock.time, t)
        while self.tick * self.dt <= t + 1e-9:
            for item in self._pending.pop(self.tick, []):
                self.inputs.append((self.tick, item.name, item.value))
            self.tick += 1
        self.now = max(self.now, t)

    def live_frame(self) -> RGroup:
        """The render object tree at now. Segments that wait for an event
        hold: no events fire yet, so the scene holds at the first one."""
        return self._prepared.state_at(self._compiled_now())

    def _compiled_now(self) -> float:
        """Each ``next`` input releases the next click hold (a ``next``
        that comes before the hold is reached is queued); other events
        hold for now."""
        nexts = [tick * self.dt for tick, name, _ in self.inputs if name == NEXT]
        clicks = 0
        start = 0.0  # runner time at which the segment starts
        segments = self._prepared.segments
        for index, segment in enumerate(segments):
            if index > 0 and segment.waits_for is not None:
                if segment.offline is None or clicks >= len(nexts):
                    return segments[index - 1].end  # holding at the end of the one before
                start = max(start, nexts[clicks])
                clicks += 1
                if self.now < start:
                    return segments[index - 1].end
            if self.now - start <= segment.duration:
                return segment.offset + self.now - start
            start += segment.duration
        return self._prepared.duration
