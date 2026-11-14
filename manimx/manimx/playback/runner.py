"""SceneRunner: one scene on a clock (ADR-0002, spec "SceneRunner").

``construct()`` runs once, when the runner is made: the static scene is
compiled into a :class:`PreparedScene`, as ``Scene.prepare`` always did
(``prepare()`` is this runner on a :class:`VirtualClock` with no inputs).
After that the runner only moves forward in time. Inputs sent to it are
stamped to the next tick of a fixed 60 Hz grid, so the list ``inputs``
of (tick, name, value) does not depend on when the host happened to call
``advance``, and sending the same list again gives the same scene.

An input runs the scene's handlers (``Scene.on``). A handler uses the
normal authoring API with the compiler's cursor at "now"; what it places
is a **fragment**, appended to the growing ``PreparedScene``:

- It enters authoring order at "now": its placements take the orders
  right after the last placement that starts at or before now, and later
  placements move up by as many. Static code after now still runs and
  starts from wherever the fragment left a signal. Orders stay unique.
- Placed during a hold (past its segment's end, waiting for an event),
  it extends that segment, and later segments move back if they must.
- An input named like the event a segment waits for releases that hold.

The plan is appended to after each fragment (``PreparedScene.append``),
not made again: a fragment costs what it touches, not the scene's size.
"""

from __future__ import annotations

import dataclasses
import math
import time as _time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from ..animation.authoring import _active
from ..animation.scene import LivePart
from .live import LiveGame

if TYPE_CHECKING:
    from ..robjects import Frame
    from ..robjects import RGroup
    from ..animation.nodes.widget import Widget
    from ..animation.scene import PreparedScene, Scene, SceneCompiler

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
        from ..animation.scene import _no_cycle_collection

        self.scene = scene
        self.clock = clock if clock is not None else VirtualClock()
        self.dt = 1.0 / tick_rate
        self.tick = 0
        """The next tick to run."""
        self.now = 0.0
        """Global time the runner has advanced to."""
        self.inputs: list[tuple[int, str, Any]] = []
        """Every input that has run, stamped: (tick, name, value)."""
        self.ended: list[int] = []
        """The tick on which each live part that has ended ended, in order."""
        self.started: list[int] = []
        """The tick on which each live part that has started started, in order."""
        self._pending: dict[int, list[Input]] = {}
        self._fired: dict[str, float] = {}
        """Events released by an input, at their global time."""
        self._compiler: SceneCompiler
        """The scene's compiler, kept after construct() to compile fragments."""
        self._game: LiveGame | None = None
        self._games_run = 0
        """How many of the scene's live parts have started."""
        with _no_cycle_collection():
            self._prepared, self._compiler = scene._prepare()

    @property
    def prepared(self) -> PreparedScene:
        """The scene compiled so far (a running game's recorded chunks
        are appended to it on this read)."""
        if self._game is not None:
            self._game.flush()
        return self._prepared

    @property
    def live_parts(self) -> list[LivePart]:
        """The scene's live parts (``Scene.play_live``), in play order."""
        return self._compiler.live_parts

    @property
    def live_game(self) -> LiveGame | None:
        """The live part running now (``Scene.play_live``), if any."""
        return self._game

    def compiled_at(self, g: float) -> float:
        """The compiled time shown at global time ``g`` (a hold runs on
        past its segment's end)."""
        return self._compiled_at(g)[1]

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
            at = self.tick * self.dt
            for item in self._pending.pop(self.tick, []):
                self.inputs.append((self.tick, item.name, item.value))
                if self._game is not None and self._game.take(item.name, item.value):
                    self._end_game()
                self._run_input(item, at)
            if self._game is not None:
                if self._game.step(self.dt):
                    self._end_game()
                    self._run_input(Input(self._games_part.end_event), at)  # not an input: until() ended it
            else:
                self._start_game(at)
            self.tick += 1
        self.now = max(self.now, t)

    def live_frame(self) -> RGroup:
        """The render object tree at now; a segment waiting for an event
        that has not come holds the end of the one before."""
        if self._game is not None:
            return self._game.frame()
        return self._prepared.state_at(self.shown_time)

    @property
    def shown_time(self) -> float:
        """The compiled time shown at now: it stops at the end of a
        segment that waits (a hold), so it stays the same for as long as
        the picture does (a live part aside, whose picture is the game's)."""
        index, compiled = self._compiled_at(self.now)
        return min(compiled, self._prepared.segments[index].end)

    def live_view(self) -> Frame:
        """:meth:`live_frame` seen through the scene's camera, ready for a renderer."""
        frame = self._prepared.frame_at(self.shown_time)
        if self._game is None:
            return frame
        # During a live part the camera is the hold's, the tree the game's now.
        root = self._game.frame()
        return tuple(dataclasses.replace(view, root=root) for view in frame)

    def widgets(self) -> dict[str, Widget]:
        """The scene's widgets by name."""
        from ..animation.nodes.widget import Widget

        return {node.name: node for root in self._prepared.roots for node in root.family() if isinstance(node, Widget)}

    def widget(self, name: str) -> Widget:
        """The widget ``name``; a LookupError in plain words if there is none."""
        widgets = self.widgets()
        if name not in widgets:
            known = ", ".join(sorted(widgets)) or "none"
            raise LookupError(f"This slide has no widget named '{name}'. Its widgets are: {known}.")
        return widgets[name]

    def value_now(self, widget: Widget) -> float:
        """``widget``'s value at now."""
        plan = self._prepared.plan
        plan.evaluate(self.shown_time)
        return float(plan.value(widget.value))

    # -- global time to compiled time ------------------------------------------

    @property
    def segment_starts(self) -> list[float]:
        """Start of each segment of the Log whose event has come, in
        order, on this runner's clock."""
        starts = [0.0]
        segments = self._prepared.segments
        for previous, segment in zip(segments, segments[1:], strict=False):
            fired = self._fired.get(segment.waits_for) if segment.waits_for is not None else None
            if segment.waits_for is not None and fired is None:
                break
            starts.append(max(starts[-1] + previous.duration, fired or 0.0))
        return starts

    def _compiled_at(self, g: float) -> tuple[int, float]:
        """(segment index, compiled time) at global time ``g``. Past a
        segment's end (a hold) compiled time runs on beyond it, so a
        fragment placed there extends the segment."""
        starts = self.segment_starts
        index = max(i for i, start in enumerate(starts) if start <= g + 1e-12)
        return index, self._prepared.segments[index].offset + g - starts[index]

    # -- live parts ---------------------------------------------------------------

    def _start_game(self, at: float) -> None:
        """Start the next live part once its hold is reached."""
        parts = self._compiler.live_parts
        if self._games_run >= len(parts):
            return
        part = parts[self._games_run]
        starts = self.segment_starts
        if part.segment >= len(starts):
            return  # its segment waits for an event not fired yet
        if at < starts[part.segment] + part.begin - self._prepared.segments[part.segment].offset - 1e-9:
            return
        self._games_run += 1
        self.started.append(self.tick)
        self._games_part = part
        self._game = LiveGame(self, part, at)

    def _end_game(self) -> None:
        game, self._game = self._game, None
        self.ended.append(self.tick)
        game.end()

    # -- inputs and fragments ---------------------------------------------------

    def _run_input(self, item: Input, at: float) -> None:
        segments = self._prepared.segments
        if any(segment.waits_for == item.name for segment in segments) and item.name not in self._fired:
            self._fired[item.name] = at
        if item.name == NEXT:  # releases the first click not yet released; early ones queue
            click = next((s.waits_for for s in segments if s.offline is not None and s.waits_for not in self._fired), None)
            if click is not None:
                self._fired[click] = at
        if item.name.startswith("widget:"):  # the value first, so handlers see it
            widget = self.widget(item.name.removeprefix("widget:"))
            value = widget.checked(item.value)
            self._fragment(at, lambda: widget.set_value(value))
        handlers = self.scene.handlers.get(item.name, [])
        if handlers:
            self._fragment(at, lambda: [handler(item.value) for handler in handlers])

    def _fragment(self, at: float, body: Any) -> None:
        """Run ``body`` with the kept compiler's cursor at global ``at`` and
        append what it places."""
        prepared, compiler = self._prepared, self._compiler
        # Placements and tracks spliced into the prepared scene since (an
        # edit layer's hand-set keys) join the compiler first, so the
        # fragment's orders move theirs up too and no rebuild of
        # prepared.placements from the compiler drops them.
        spliced = [placement for placement in prepared.placements if placement not in compiler.placements]
        if spliced:
            compiler.placements = sorted(compiler.placements + spliced, key=lambda placement: placement.order)
        for track in prepared.tracks:
            compiler.tracks.setdefault(track.signal.id, track)
        if self._game is not None:
            self._game.flush()  # its chunks take their orders before the fragment's
        index, now = self._compiled_at(at)
        segment = prepared.segments[index]
        before = len(compiler.placements)
        compiler.cursor = now
        compiler.segments = list(prepared.segments[:index])
        compiler.segment_start = segment.offset
        compiler.segment_event = segment.waits_for
        compiler.segment_emits, compiler.segment_retimes, compiler.segment_sounds = [], [], []
        compiler.at_cursor = True
        self.scene._compiler = compiler
        token = _active.set(compiler)
        try:
            body()
            for running in list(compiler.running):  # started and not stopped: they end with the fragment
                compiler._end(running, compiler.cursor)
        finally:
            _active.reset(token)
            self.scene._compiler = None
            compiler.at_cursor = False
        new = compiler.placements[before:]
        if not new and not compiler.segment_emits and not compiler.segment_sounds and not compiler.segment_retimes:
            return
        end = max([compiler.cursor, *(placement.end for placement in new)])
        moved = self._extend_segment(index, end, before)
        self._insert_at_now(new, now)
        prepared.placements = list(compiler.placements)
        prepared.tracks = list(compiler.tracks.values())
        prepared.roots = list(compiler.roots)
        prepared.append(new, moved)  # start values, and the plan appended to

    def _extend_segment(self, index: int, end: float, before: int, stay: frozenset[float] = frozenset()) -> list:
        """Make segment ``index`` reach ``end`` and take the fragment's
        emits, retimes and sounds; later segments move back if the gap to
        them got smaller than ``SEGMENT_GAP``. Returns the placements
        that moved. Placements whose order is in ``stay`` (a live game's
        chunks, placed in the hold) do not move."""
        from ..animation.scene import SEGMENT_GAP

        prepared, compiler = self._prepared, self._compiler
        segments = prepared.segments
        segment = segments[index]
        segments[index] = dataclasses.replace(
            segment,
            duration=max(segment.duration, end - segment.offset),
            emits=segment.emits + tuple(compiler.segment_emits),
            retimes=segment.retimes + tuple(compiler.segment_retimes),
            sounds=segment.sounds + tuple(compiler.segment_sounds),
        )
        moved = []
        if index + 1 < len(segments):
            need = segments[index].end + SEGMENT_GAP - segments[index + 1].offset
            if need > 0:
                after = segments[index + 1].offset
                for placement in compiler.placements[:before]:  # not the fragment itself
                    if placement.start >= after and placement.order not in stay:
                        placement.start += need
                        moved.append(placement)
                for i in range(index + 1, len(segments)):
                    segments[i] = dataclasses.replace(segments[i], offset=segments[i].offset + need)
        play_offset = 0.0
        for i, item in enumerate(segments):
            segments[i] = dataclasses.replace(item, play_offset=play_offset)
            play_offset += item.duration
        prepared.duration = segments[-1].end
        return moved

    def _insert_at_now(self, new: list, now: float) -> None:
        """Give ``new`` the range of orders right after the last earlier
        placement starting at or before ``now``; later ones move up."""
        compiler = self._compiler
        old = compiler.placements[: len(compiler.placements) - len(new)]
        anchor = max((p.order for p in old if p.start <= now + 1e-12), default=-1)
        for placement in old:
            if placement.order > anchor:
                placement.order += len(new)
        for i, placement in enumerate(new):
            placement.order = anchor + 1 + i
        compiler.placements.sort(key=lambda placement: placement.order)
        for track in {entry.track for placement in new for entry in placement.entries}:
            track.entries.sort(key=lambda entry: entry.placement.order)
        compiler.order = math.floor(max(placement.order for placement in compiler.placements)) + 1  # orders may be fractions
