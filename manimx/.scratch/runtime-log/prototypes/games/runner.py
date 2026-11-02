"""Prototype: a game is a live Simulation.

The fragments prototype wrote every game tick as track entries, so a tick
cost grew with the length of the game (18 ms at tick 600). Here a game is
a :class:`LiveSimulation` (a ``manimx.animation.Simulation`` that is not
baked while ``construct()`` runs):

* ``construct()`` calls ``self.play_live(game)``. That closes nothing
  yet and records nothing: it ends the current segment with a hold
  (``wait_for("game:end")``), so the game is the segment before that hold.
* Live, :class:`GameRunner` runs ``game.step(dt)`` once per tick on the
  fixed grid ``game.dt``. The step sets RootSignals directly, as in
  ``Simulation.bake``. The live frame is built from the Python signal
  values through the plan's own scene graph (``live_frame``): no track
  is folded for the game.
* A recorder keeps the value of every changed signal at every keyframe
  (``keyframe_rate``) and, every ``chunk_ticks`` ticks, appends one
  :class:`RecordedChunk` placement (``Keyframes`` contributions, one entry
  per touched signal) to the PreparedScene. Appending costs what the
  chunk holds, never what the Log already holds. The plan is synced
  lazily, only when someone reads behind "now" (``state_at``).
* Inputs are stamped onto ticks. ``GameRunner.recorded`` lists
  ``(tick, name, value)``; replaying it on a new runner (virtual clock:
  ``advance_to``) rebuilds identical chunks.
* The game ends when ``game.until()`` is true or the input ``"end"``
  arrives: the game segment gets the game's length, later segments and
  placements move back once, their start values are recomputed (so a
  static outro continues from the game's final state), and ``"game:end"``
  is fired on the Timeline.

Rule (fragment vs later static placements): game chunks take orders
reserved at ``play_live`` (between the code before and after it), so a
static placement written after the game composes after the game.

New names (prototype only): LiveSimulation, GameScene, GameScene.play_live,
GameScene.next_click, GameRunner, RecordedChunk, GAME_END, CLICK,
chunk_ticks, live_frame, sync_plan, ORDER_RESERVE.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from manimx import _core
from manimx.animation import Scene, Simulation, Timeline
from manimx.animation import plan as plan_module
from manimx.animation.scene import SEGMENT_GAP, PreparedScene
from manimx.animation.signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear, refresh
from manimx.animation.simulation import _watched_signals

GAME_END = "game:end"
CLICK = "click"
ORDER_RESERVE = 10**9
"""Authoring orders reserved for a game's chunks (one per chunk)."""


class LiveSimulation(Simulation):
    """A Simulation that runs live on inputs instead of being baked.

    ``step(dt)`` reads :attr:`held` (keys held down) and :attr:`pressed`
    (inputs that arrived on this tick, ``(name, value)``)."""

    def __init__(self, step: Callable[[float], Any], dt: float = 1 / 60, until: Callable[[], bool] | None = None,
                 keyframe_rate: float | None = None, max_time: float = math.inf) -> None:
        super().__init__(step, dt=dt, until=until or (lambda: False), max_time=max_time,
                         keyframe_rate=keyframe_rate or 1.0 / dt)
        self.held: set[str] = set()
        self.pressed: list[tuple[str, Any]] = []


class RecordedChunk(Simulation):
    """``chunk_ticks`` recorded ticks as one placement: a Simulation that
    is already baked (``times`` from 0, ``_keyframes`` per touched signal)."""

    def __init__(self, times: list[float], keyframes: dict[int, tuple[Any, list[Any]]]) -> None:
        super().__init__(lambda dt: None, dt=1.0, duration=max(times[-1], 1e-9))
        self.times = np.array(times)
        self._keyframes = keyframes
        self.run_time = times[-1]
        self._baked = True


class GameScene(Scene):
    """A Scene whose construct() may hold live games and clicks."""

    def __init__(self) -> None:
        super().__init__()
        self.games: list[tuple[int, LiveSimulation, int]] = []
        """(segment index, game, first reserved order) per play_live."""
        self.clicks = 0

    def next_click(self) -> None:
        self.wait_for(f"{CLICK}:{self.clicks}")
        self.clicks += 1

    def play_live(self, game: LiveSimulation) -> None:
        compiler = self._compiler
        segment = len(compiler.segments)
        if any(p.end > compiler.cursor + 1e-12 for p in compiler.placements):
            raise ValueError("prototype: nothing static may still run when a game starts")
        self.games.append((segment, game, compiler.order))
        compiler.order += ORDER_RESERVE
        self.wait_for(GAME_END)


class GameRunner:
    """Runs a prepared GameScene live on a virtual clock (``advance_to``)."""

    def __init__(self, scene: GameScene, chunk_ticks: int = 30) -> None:
        self.scene = scene
        self.prepared: PreparedScene = scene.prepare()
        self.timeline = Timeline(live=True)
        self.clip = self.timeline.add(self.prepared)
        self.chunk_ticks = chunk_ticks
        self.clicks_fired = 0
        self.now = 0.0
        self.pending: list[tuple[float, str, Any]] = []
        self.recorded: list[tuple[int, str, Any]] = []
        """Inputs stamped to ticks: (tick, name, value)."""
        self.chunks: list[RecordedChunk] = []
        self.shown: list[tuple[float, dict[int, Any]]] = []
        """(compiled time, values of watched signals) shown live per tick (if keep_shown)."""
        self.keep_shown = False
        self.game_index = 0
        self.game: LiveSimulation | None = None  # running
        self.dirty_tracks: set[SignalTrack] = set()
        self._entry_cache: dict[int, list[tuple]] = {}
        self._plan_tracks: dict[int, int] = {}
        self.plan_syncs = 0
        self.game_start_global = 0.0
        self._maybe_start_game()

    # -- inputs and the clock ---------------------------------------------------

    def input(self, name: str, time: float, value: Any = None) -> None:
        if time < self.now:
            raise ValueError("inputs arrive in time order")
        self.pending.append((time, name, value))

    def replay(self, recorded: list[tuple[int, str, Any]], ticks: int) -> None:
        """Feed tick-stamped inputs (from another run) and run ``ticks`` ticks."""
        by_tick: dict[int, list[tuple[str, Any]]] = {}
        for tick, name, value in recorded:
            by_tick.setdefault(tick, []).append((name, value))
        for _ in range(ticks):
            if self.game is None:
                break
            self._tick(by_tick.get(self.tick, []))

    def advance_to(self, g: float) -> None:
        while True:
            if self.game is not None:
                at = self.game_start_global + self.tick * self.game.dt
                if at > g + 1e-12:
                    break
                arrived = []
                while self.pending and self.pending[0][0] <= at + 1e-12:
                    _, name, value = self.pending.pop(0)
                    arrived.append((name, value))
                self._tick(arrived)
            else:
                if not self.pending or self.pending[0][0] > g:
                    break
                time, name, value = self.pending.pop(0)
                if name == CLICK:
                    self.timeline.fire(f"{CLICK}:{self.clicks_fired}", time)
                    self.clicks_fired += 1
                    self._maybe_start_game()
        self.now = g

    # -- the game ---------------------------------------------------------------

    def _maybe_start_game(self) -> None:
        if self.game_index >= len(self.scene.games):
            return
        k, game, order = self.scene.games[self.game_index]
        segment = self.prepared.segments[k]
        if segment.waits_for is not None and segment.waits_for not in self.timeline.event_times():
            return  # waits for a click not fired yet
        self.timeline._ensure_resolved()
        timing = self.clip.timings[k]
        self.game_start_global = timing.start
        self.game, self.segment, self.next_order = game, k, order
        self.offset = segment.offset
        self.tick = 0
        game.time = 0.0
        self.prepared.evaluate(self.offset)  # Python signals: the state the game starts from
        self.watched = _watched_signals(self.prepared.roots)
        self.watched_items = list(self.watched.items())
        self.versions = {key: s.version for key, s in self.watched_items}
        self.chunk_times = [0.0]
        self.chunk_values: dict[int, list[Any]] = {}
        self.chunk_start_values = {key: s.value for key, s in self.watched_items}
        self._game_start_values = dict(self.chunk_start_values)
        self._chunk_base = 0.0
        self.chunk_ticks_done = 0
        self.interval = 1.0 / game.keyframe_rate
        self.next_keyframe = self.interval
        plan = self.prepared.plan
        self._kinds = [plan_module._kind_code(s.kind) for s in plan._signals]
        self._live_signals = plan._signals

    def _tick(self, arrived: list[tuple[str, Any]]) -> None:
        game = self.game
        for name, value in arrived:
            self.recorded.append((self.tick, name, value))
            if name.startswith("down:"):
                game.held.add(name[5:])
            elif name.startswith("up:"):
                game.held.discard(name[3:])
        game.pressed = arrived
        ended = any(name == "end" for name, _ in arrived)
        if not ended:
            game.step(game.dt)
            game.time += game.dt
            self.tick += 1
            self.chunk_ticks_done += 1
            if game.time >= self.next_keyframe - 1e-9:
                self._keyframe()
                self.next_keyframe = (math.floor(game.time / self.interval + 1e-9) + 1) * self.interval
            ended = game.until()
        if self.keep_shown:
            self.shown.append((self.offset + game.time, {k: s.value for k, s in self.watched_items}))
        if ended:
            if self.chunk_times[-1] < game.time - 1e-12:
                self._keyframe()
            self._close_chunk()
            self._end_game()
        elif self.chunk_ticks_done >= self.chunk_ticks:
            self._close_chunk()

    def _keyframe(self) -> None:
        """Record the value of every signal changed since the last keyframe."""
        t = self.game.time - self.chunk_base()
        n = len(self.chunk_times)
        self.chunk_times.append(t)
        versions = self.versions
        for key, signal in self.watched_items:
            version = signal.version
            if version != versions[key]:
                versions[key] = version
                values = self.chunk_values.get(key)
                if values is None:  # first change in this chunk: hold until now
                    values = self.chunk_values[key] = [self.chunk_start_values[key]] * n
                values.append(signal.value)
        for key, values in self.chunk_values.items():
            if len(values) <= n:
                values.append(values[-1])

    def chunk_base(self) -> float:
        return self._chunk_base

    def _close_chunk(self) -> None:
        """Append the chunk as one placement; O(signals touched in the chunk)."""
        self.chunk_ticks_done = 0
        base = self.chunk_base()
        times, values = self.chunk_times, self.chunk_values
        if len(times) > 1 and values:
            chunk = RecordedChunk(times, {key: (self.watched[key], v) for key, v in values.items()})
            start = self.offset + base
            placement = Placement(chunk, start, times[-1], self.next_order, linear)
            self.next_order += 1
            compiler_tracks = {track.signal.id: track for track in self.prepared.tracks}
            for index, key in enumerate(values):
                track = self._track(key, compiler_tracks)
                entry = Entry(placement, Change.ABSOLUTE, track, index, values[key][0])
                placement.entries.append(entry)
                position = bisect.bisect_right(track.entries, placement.order, key=lambda e: e.placement.order)
                track.entries.insert(position, entry)
                self.dirty_tracks.add(track)
            self.prepared.placements.append(placement)
            self.chunks.append(chunk)
        self._chunk_base = self.game.time
        self.chunk_start_values = {key: s.value for key, s in self.watched_items}
        self.chunk_times = [0.0]
        self.chunk_values = {}
        self.next_keyframe = (math.floor(self.game.time / self.interval + 1e-9) + 1) * self.interval

    def _track(self, key: int, tracks: dict[int, SignalTrack]) -> SignalTrack:
        track = tracks.get(key)
        if track is None:
            signal = self.watched[key]
            track = SignalTrack(signal)
            track.base = self._base_of(key)
            self.prepared.tracks.append(track)
            tracks[key] = track
        return track

    def _base_of(self, key: int) -> Any:
        """A signal without a track before the game: its value when the game started."""
        return self._game_start_values[key]

    def _end_game(self) -> None:
        """Give the game segment its length; later segments move back once."""
        prepared, k, game = self.prepared, self.segment, self.game
        segment = prepared.segments[k]
        prepared.segments[k] = dataclasses.replace(segment, duration=game.time)
        need = 0.0
        if k + 1 < len(prepared.segments):
            need = prepared.segments[k].end + SEGMENT_GAP - prepared.segments[k + 1].offset
        if need > 0:
            after = prepared.segments[k + 1].offset
            for placement in prepared.placements:
                if placement.start >= after and not isinstance(placement.animation, RecordedChunk):
                    placement.start += need
            for i in range(k + 1, len(prepared.segments)):
                prepared.segments[i] = dataclasses.replace(prepared.segments[i], offset=prepared.segments[i].offset + need)
        play_offset = 0.0
        for i, seg in enumerate(prepared.segments):
            prepared.segments[i] = dataclasses.replace(seg, play_offset=play_offset)
            play_offset += seg.duration
        prepared.duration = prepared.segments[-1].end
        # the static code after the game continues from the game's final state
        later = [p for p in prepared.placements if p.order >= self.next_order]
        refresh(later)
        prepared._plan = None  # moved placements: rebuilt once, on next read
        self.dirty_tracks.clear()
        self._entry_cache.clear()
        self.timeline._dirty = True
        self.timeline.fire(GAME_END, self.game_start_global + game.time)
        self.game = None
        self.game_index += 1
        self._maybe_start_game()

    # -- frames -------------------------------------------------------------------

    def live_frame(self):
        """The render object tree shown now. During a game: built from the
        Python signal values through the plan's scene graph (no folding)."""
        if self.game is None:
            compiled = self.clip.compiled_time(self.now)
            return self.prepared.state_at(compiled if compiled is not None else self.prepared.duration)
        prepared = self.prepared
        prepared.time.set(scene_time=prepared.segments[self.segment].play_offset + self.game.time,
                          global_time=self.game_start_global + self.game.time)
        state = _core.FrameState(self._kinds, [s.value for s in self._live_signals])
        return prepared.plan.graph.snapshot(state, prepared.uid)

    def sync_plan(self) -> None:
        """Bring the plan's evaluator up to the appended chunks (lazy: only
        when reading behind now). Each dirty track is given again as a new
        track (later tracks win); only the new entries are converted."""
        plan = self.prepared.plan
        for track in self.dirty_tracks:
            entries = [_plan_entry(e) for e in track.entries]
            plan.evaluator.add_track(plan.slot(track.signal), track.base, entries)
        self.plan_syncs += bool(self.dirty_tracks)
        self.dirty_tracks.clear()

    def state_at(self, compiled: float):
        """Scrub: the Log's tree at compiled time (pure behind now)."""
        self.sync_plan()
        return self.prepared.state_at(compiled)

    def value_at(self, compiled: float, key: int) -> Any:
        self.sync_plan()
        plan = self.prepared.plan
        plan.evaluate(compiled)
        return plan.value(self.watched[key])


def _plan_entry(entry: Entry) -> tuple:
    planned = entry.placement.animation.planned_contributions()[entry.index]
    return plan_module._entry(entry, plan_module._contribution(planned))


__all__ = ["CLICK", "GAME_END", "GameRunner", "GameScene", "LiveSimulation", "RecordedChunk"]
