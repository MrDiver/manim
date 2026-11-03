"""Live parts: a Simulation run on input (``Scene.play_live``, spec
"Live Simulation").

``play_live(simulation)`` in ``construct()`` records a :class:`LivePart`
and ends the current segment with a hold on ``"<name>:end"``. Offline
(``prepare()``, no inputs) the hold is all there is. A
:class:`SceneRunner` that reaches the hold starts a :class:`LiveGame`:

* Each tick (after that tick's inputs) runs ``simulation.step(dt)`` with
  the runner's tick length. The step sets RootSignals directly, as in
  ``Simulation.bake``. ``"key:<key>"`` inputs (value True: down, False:
  up) change ``simulation.held``.
* Every tick records the value of each signal changed since the tick
  before, and every :data:`CHUNK_TICKS` ticks the recorded ticks become
  one :class:`RecordedChunk` placement (``Keyframes``, one entry per
  touched signal), placed in authoring order right after what starts
  before it. Recording every tick makes scrubbing give exactly the live
  frames, with no interpolation error (spec §3.3: 20 keyframes per
  second erred by up to 0.13 units at bounces).
* The plan is not touched while the game runs: chunks wait in
  :attr:`LiveGame.pending` and are appended (``PreparedScene.append``)
  when someone reads the scene (``SceneRunner.prepared``), so a tick
  costs what the step changes, not what the scene has recorded.
* The live frame (:meth:`LiveGame.frame`) is built from the Python
  signal values and versions through a scene graph of its own: a
  ``FrameState`` that carries the signals' versions lets the graph
  rebuild only the nodes that changed (a state with every version 1 left
  the graph showing the first frame forever).
* The game ends when ``until()`` is true or the input ``"<name>:end"``
  arrives (that tick runs no step). Its segment gets the game's length,
  later segments move back if they must, and the static code after them
  continues from the game's final state (start values refreshed). Then
  ``"<name>:end"`` releases the hold and its handlers run as a fragment,
  so an outro in ``self.on("<name>:end", ...)`` starts at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _core
from .authoring import _active
from .signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear
from .simulation import Simulation, _watched_signals

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..robjects import RGroup
    from .runner import SceneRunner

CHUNK_TICKS = 30
"""Ticks recorded into one placement."""

KEY = "key:"
"""Prefix of the inputs that press (value True) or release a key."""


@dataclass(frozen=True)
class LivePart:
    """One ``play_live`` call: where it sits in the compiled scene."""

    simulation: Simulation
    name: str
    segment: int
    """The segment whose hold the game fills."""
    begin: float
    """Compiled time at ``play_live`` (the segment's end)."""

    @property
    def end_event(self) -> str:
        return f"{self.name}:end"


class RecordedChunk(Simulation):
    """Recorded ticks of a live game as one placement: a Simulation that
    is already baked (``times`` from 0, keyframes per touched signal)."""

    def __init__(self, times: list[float], keyframes: dict[int, tuple[Any, list[Any]]]) -> None:
        super().__init__(lambda dt: None, dt=1.0, duration=max(times[-1], 1e-9))
        self.times = np.array(times)
        self._keyframes = keyframes
        self.run_time = times[-1]
        self._baked = True


class LiveGame:
    """A :class:`LivePart` running on ``runner``, started at global ``at``."""

    def __init__(self, runner: SceneRunner, part: LivePart, at: float) -> None:
        from .plan import _kind_code, scene_graph

        self.runner = runner
        self.part = part
        self.simulation = simulation = part.simulation
        prepared = runner._prepared
        segment = prepared.segments[part.segment]
        self.start = at
        """Global time of game time 0."""
        self.begin = segment.offset + at - runner.segment_starts[part.segment]
        """Compiled time of game time 0: the hold's compiled time at ``at``."""
        self.scene_time = segment.play_offset + self.begin - segment.offset
        simulation.time = 0.0
        simulation.held = set()
        prepared.evaluate(self.begin)  # the Python signals: the state the game starts from
        self.watched = _watched_signals(prepared.roots)
        self.start_values = {key: signal.value for key, signal in self.watched.items()}
        self.versions = {key: signal.version for key, signal in self.watched.items()}
        self.pending: list[Placement] = []
        """Chunks not appended to the plan yet."""
        plan = prepared.plan
        self._signals = plan.signals
        self._kinds = [_kind_code(signal.kind) for signal in self._signals]
        self._graph = scene_graph(prepared.roots, plan.slot, lambda root: plan.slot(root.present))
        self._new_chunk()

    # -- ticks ------------------------------------------------------------------

    def take(self, name: str, value: Any) -> bool:
        """An input on this tick; True if it ends the game."""
        if name.startswith(KEY):
            (self.simulation.held.add if value else self.simulation.held.discard)(name[len(KEY) :])
        return name == self.part.end_event

    def step(self, dt: float) -> bool:
        """Run one tick; True if ``until()`` ended the game."""
        simulation = self.simulation
        token = _active.set(None)  # inside a step, changes set signals directly
        try:
            simulation.step(dt)
        finally:
            _active.reset(token)
        simulation.time += dt
        self._record()
        if simulation.until is not None and simulation.until():
            return True
        if simulation.duration is not None and simulation.time >= simulation.duration - 1e-12:
            return True
        if len(self.times) > CHUNK_TICKS:
            self._close_chunk()
        return False

    def _new_chunk(self) -> None:
        self.chunk_base = self.simulation.time
        self.times = [0.0]
        self.values: dict[int, list[Any]] = {}
        self.chunk_start = {key: signal.value for key, signal in self.watched.items()}

    def _record(self) -> None:
        """Every watched signal changed since the tick before, at this tick."""
        n = len(self.times)
        self.times.append(self.simulation.time - self.chunk_base)
        versions = self.versions
        for key, signal in self.watched.items():
            version = signal.version
            if version != versions[key]:
                versions[key] = version
                values = self.values.get(key)
                if values is None:  # first change in this chunk: held until now
                    values = self.values[key] = [self.chunk_start[key]] * n
                values.append(signal.value)
        for values in self.values.values():
            if len(values) <= n:
                values.append(values[-1])

    def _close_chunk(self) -> None:
        """Place the recorded ticks as one placement; costs what the chunk
        holds (and the orders of the placements after it)."""
        times, values = self.times, self.values
        if len(times) > 1 and values:
            compiler = self.runner._compiler
            chunk = RecordedChunk(times, {key: (self.watched[key], v) for key, v in values.items()})
            start = self.begin + self.chunk_base
            placement = Placement(chunk, start, times[-1], len(compiler.placements), linear)
            for index, key in enumerate(values):
                track = compiler.tracks.get(key)
                if track is None:  # no track before the game: its value then is its base
                    track = compiler.tracks[key] = SignalTrack(self.watched[key])
                    track.base = self.start_values[key]
                entry = Entry(placement, Change.ABSOLUTE, track, index, values[key][0])
                placement.entries.append(entry)
                track.entries.append(entry)
            compiler.placements.append(placement)
            self.runner._insert_at_now([placement], start)
            self.pending.append(placement)
        self._new_chunk()

    # -- the end and the plan ---------------------------------------------------

    def end(self) -> None:
        """Close the last chunk and give the game's segment its length."""
        self._close_chunk()
        compiler = self.runner._compiler
        compiler.segment_emits, compiler.segment_cues, compiler.segment_sounds = [], [], []
        chunks = frozenset(p.order for p in compiler.placements if p.start >= self.begin - 1e-12 and isinstance(p.animation, RecordedChunk))
        moved = self.runner._extend_segment(self.part.segment, self.begin + self.simulation.time, len(compiler.placements), chunks)
        self.flush(moved)

    def flush(self, moved: Sequence[Placement] = ()) -> None:
        """Append the pending chunks, and the ticks recorded since the last
        one as a shorter chunk, to the PreparedScene and its plan: a read
        sees the game up to now."""
        if len(self.times) > 1:
            self._close_chunk()
        if not self.pending and not moved:
            return
        prepared, compiler = self.runner._prepared, self.runner._compiler
        prepared.placements = list(compiler.placements)
        prepared.tracks = list(compiler.tracks.values())
        new, self.pending = self.pending, []
        prepared.append(new, moved)

    # -- the live frame ---------------------------------------------------------

    def frame(self) -> RGroup:
        """The render object tree now, from the signals' current values."""
        prepared = self.runner._prepared
        time = self.simulation.time
        prepared.time.set(scene_time=self.scene_time + time, global_time=self.start + time)
        signals = self._signals
        values = [signal.value for signal in signals]  # a derived signal's version is current after its value
        state = _core.FrameState(self._kinds, values, [signal.version for signal in signals])
        return self._graph.snapshot(state, prepared.uid)


__all__ = ["CHUNK_TICKS", "LiveGame", "LivePart", "RecordedChunk"]
