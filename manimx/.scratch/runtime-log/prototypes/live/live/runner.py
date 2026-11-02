"""SceneRunner: one scene, a clock, a tick grid, handlers and live games
(design.md §3.1–3.3). Merges prototypes/fragments and prototypes/games.

Orders. After construct() every static placement gets order ``i *
ORDER_STRIDE``. Whatever is appended later (fragments, RecordedChunks,
edit curves) gets ``base + n``: ``base`` is the stride block of the last
placement that starts at or before "now" (for a game: the last placement
authored before ``play_live``), ``n`` a runner-wide counter. Orders stay
unique scene-wide, nothing is renumbered, and an appended placement
composes after everything before "now" and before every later static
placement (the fragment rule of design.md §3.2).

Determinism: inputs are stamped to tick indices (``inputs``: (tick, name,
value)); the same list sent to a new runner rebuilds the same Log.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from manimx import _core
from manimx.animation import Simulation, Timeline
from manimx.animation import plan as plan_module
from manimx.animation.authoring import _active
from manimx.animation.scene import SEGMENT_GAP, PreparedScene, _no_cycle_collection
from manimx.animation.signals.signal_tracks import Change, Entry, Placement, SignalTrack, linear, refresh
from manimx.animation.simulation import _watched_signals

from .clock import VirtualClock
from .scene import CLICK, LivePart, call_handler, compile_scene
from .widgets import Slider

ORDER_STRIDE = 10**9
TICK_RATE = 60.0


@dataclass(frozen=True)
class Input:
    name: str
    value: object = None


class RecordedChunk(Simulation):
    """``chunk_ticks`` recorded ticks of a live Simulation as one placement
    (already baked: ``times`` from 0, keyframes per touched signal)."""

    def __init__(self, times: list[float], keyframes: dict[int, tuple[Any, list[Any]]]) -> None:
        super().__init__(lambda dt: None, dt=1.0, duration=max(times[-1], 1e-9))
        self.times = np.array(times)
        self._keyframes = keyframes
        self.run_time = times[-1]
        self._baked = True


class SceneRunner:
    def __init__(self, scene, clock=None, tick_rate: float = TICK_RATE, chunk_ticks: int = 30) -> None:
        self.scene = scene
        self.clock = clock or VirtualClock()
        scene.live = True
        # As Scene.prepare does (cycle collector paused, result frozen).
        with _no_cycle_collection():
            self._prepared, self.compiler = compile_scene(scene)
        for i, placement in enumerate(sorted(self.compiler.placements, key=lambda p: p.order)):
            placement.order = i * ORDER_STRIDE
        self.compiler.placements.sort(key=lambda p: p.order)
        self.compiler.order = len(self.compiler.placements) * ORDER_STRIDE
        self._prepared.placements = self.compiler.placements
        self.timeline = Timeline(live=True)
        self.clip = self.timeline.add(self._prepared)
        self.dt = 1.0 / tick_rate
        self.chunk_ticks = chunk_ticks
        self.tick = 0
        """The next tick to run."""
        self.now = 0.0
        self.pending: dict[int, list[Input]] = {}
        self.inputs: list[tuple[int, str, Any]] = []
        self.clicks_fired = 0
        self.handlers: dict[str, list[Callable]] = getattr(scene, "handlers", {})
        self.parts: list[LivePart] = list(getattr(scene, "live_parts", []))
        self.part_index = 0
        self.game: LivePart | None = None
        self._counter = 0
        self._dirty: set[SignalTrack] = set()
        self._rebuild = False
        self.widgets = {n.name: n for r in self._prepared.roots for n in r.family() if isinstance(n, Slider)}

    # -- the interface ----------------------------------------------------------

    @property
    def prepared(self) -> PreparedScene:
        """The growing Log; its plan is synced here, lazily."""
        self._sync_plan()
        return self._prepared

    def send(self, item: Input, tick: int | None = None) -> None:
        """Stamp ``item`` to the next tick (or ``tick``, when replaying)."""
        tick = self.tick if tick is None else tick
        if tick < self.tick:
            raise ValueError("inputs arrive in time order")
        self.pending.setdefault(tick, []).append(item)

    def replay(self, inputs: list[tuple[int, str, Any]], until: float) -> None:
        for tick, name, value in inputs:
            if tick * self.dt <= until + 1e-9:
                self.send(Input(name, value), tick)
        self.advance(to=until)

    def advance(self, to: float | None = None) -> None:
        t = self.clock.now() if to is None else float(to)
        if isinstance(self.clock, VirtualClock):
            self.clock.time = max(self.clock.time, t)
        while self.tick * self.dt <= t + 1e-9:
            self._run_tick()
        self.now = max(self.now, t)

    def live_frame(self):
        """The render object tree at now: from current values during a game,
        from the Log otherwise."""
        if self.game is None:
            compiled = self.clip.compiled_time(self.now)
            return self.prepared.state_at(self._prepared.duration if compiled is None else compiled)
        prepared = self.prepared
        plan = prepared.plan
        kinds = [plan_module._kind_code(s.kind) for s in plan._signals]
        state = _core.FrameState(kinds, [s.value for s in plan._signals])
        # A FrameState made from values carries version 1 for every slot,
        # and SceneGraph caches each leaf by its slots' versions: on the
        # plan's own graph every later live frame came back stale. A new
        # graph per live frame works around it (core needs: a FrameState
        # from values *and versions*, or Evaluator.set exposed).
        graph = plan_module.scene_graph(prepared.roots, plan.slot, lambda root: plan.slot(root.present))
        return graph.snapshot(state, prepared.uid)

    def click_holds(self) -> int:
        return sum(1 for s in self._prepared.segments if s.waits_for and s.waits_for.startswith(CLICK + ":"))

    def flush(self) -> None:
        """Close the open chunk of a running game (the slide is left)."""
        if self.game is not None:
            self._close_chunk()

    # -- ticks ------------------------------------------------------------------

    def _run_tick(self) -> None:
        at = self.tick * self.dt
        arrived = self.pending.pop(self.tick, [])
        game = self.game
        if game is not None:
            game.simulation.pressed = []
        for item in arrived:
            self.inputs.append((self.tick, item.name, item.value))
            self._handle(item, at)
        if self.game is not None and self.game is game and not self._game_end_requested:
            self._step_game(at)
        if self._game_end_requested:
            self._end_game(at)
        if self.game is None:
            self._maybe_start_game(at)
        self.tick += 1

    _game_end_requested = False

    def _handle(self, item: Input, at: float) -> None:
        name, value = item.name, item.value
        if name == CLICK:
            self.timeline.fire(f"{CLICK}:{self.clicks_fired}", at)
            self.clicks_fired += 1
        elif name.startswith("widget:"):
            widget = self.widgets[name[len("widget:"):]]
            self._fragment(at, lambda: widget.set_value(value))
        if self.game is not None:
            sim = self.game.simulation
            if name == f"{self.game.name}:end":
                self._game_end_requested = True
            elif name.startswith("key:"):
                key = name[4:]
                (sim.held.add if value else sim.held.discard)(key)
                sim.pressed.append((key, value))
        handlers = self.handlers.get(name, [])
        if handlers:
            self._fragment(at, lambda: [call_handler(h, value) for h in handlers])

    # -- fragments --------------------------------------------------------------

    def compiled_now(self, g: float) -> tuple[int, float]:
        """(segment index, compiled time) at global ``g``; past a segment's
        end (a hold) compiled time runs on, so a fragment extends the segment."""
        self.timeline._ensure_resolved()
        timing = [t for t in self.clip.timings if t is not None and t.start <= g + 1e-12][-1]
        if g < timing.end:
            return timing.index, timing.compiled_at(g)
        return timing.index, timing.compiled_end + (g - timing.end)

    def _allocate(self, anchor: int | None) -> int:
        base = -ORDER_STRIDE if anchor is None else (anchor // ORDER_STRIDE) * ORDER_STRIDE
        self._counter += 1
        assert self._counter < ORDER_STRIDE
        return base + self._counter

    def _fragment(self, g: float, body: Callable[[], object]) -> None:
        prepared, compiler = self._prepared, self.compiler
        k, now = self.compiled_now(g)
        segment = prepared.segments[k]
        before = len(compiler.placements)
        tracks_before, roots_before = len(compiler.tracks), len(compiler.roots)
        anchor = max((p.order for p in compiler.placements if p.start <= now + 1e-12), default=None)
        compiler.cursor = now
        compiler.segments = list(prepared.segments[:k])
        compiler.segment_start = segment.offset
        compiler.segment_event = segment.waits_for
        compiler.segment_emits, compiler.segment_cues, compiler.segment_sounds = [], [], []
        compiler.fragment_mode = True
        self.scene._compiler = compiler
        token = _active.set(compiler)
        try:
            body()
            for running in list(compiler.running):
                compiler._end(running, compiler.cursor)
        finally:
            _active.reset(token)
            self.scene._compiler = None
            compiler.fragment_mode = False
        new = compiler.placements[before:]
        if not new and not compiler.segment_emits and not compiler.segment_sounds and not compiler.segment_cues:
            return
        end = max([compiler.cursor, *(p.end for p in new)])
        moved = self._extend_segment(k, end, before)
        for placement in new:
            placement.order = self._allocate(anchor)
        compiler.placements.sort(key=lambda p: p.order)
        touched = {e.track for p in new for e in p.entries}
        for track in touched:
            track.entries.sort(key=lambda e: e.placement.order)
        lowest = min((p.order for p in new), default=0)
        refresh(compiler.placements if moved else [p for p in compiler.placements if p.order >= lowest])
        new_signals = len(compiler.tracks) != tracks_before or len(compiler.roots) != roots_before
        if new_signals:
            prepared.tracks = list(compiler.tracks.values())
            prepared.roots = list(compiler.roots)
        later = {e.track for p in compiler.placements if p.order >= lowest for e in p.entries}
        self._dirty |= touched | later
        self._rebuild |= moved or new_signals
        self.timeline._dirty = True

    def _extend_segment(self, k: int, end: float, before: int) -> bool:
        prepared, compiler = self._prepared, self.compiler
        segment = prepared.segments[k]
        prepared.segments[k] = dataclasses.replace(
            segment,
            duration=max(segment.duration, end - segment.offset),
            emits=segment.emits + tuple(compiler.segment_emits),
            sounds=segment.sounds + tuple(compiler.segment_sounds),
            cues=segment.cues + tuple(compiler.segment_cues),
        )
        return self._open_gap_after(k, exclude=set(map(id_of, compiler.placements[before:])))

    def _open_gap_after(self, k: int, exclude: set[int] = frozenset()) -> bool:
        """Move segments after ``k`` (and their placements) so that they
        start a gap after segment ``k``'s end. Returns whether anything moved."""
        prepared = self._prepared
        moved = False
        if k + 1 < len(prepared.segments):
            need = prepared.segments[k].end + SEGMENT_GAP - prepared.segments[k + 1].offset
            if need > 0:
                after = prepared.segments[k + 1].offset
                for placement in self.compiler.placements:
                    if placement.start >= after - 1e-12 and id_of(placement) not in exclude:
                        placement.start += need
                for i in range(k + 1, len(prepared.segments)):
                    prepared.segments[i] = dataclasses.replace(prepared.segments[i], offset=prepared.segments[i].offset + need)
                moved = True
        play_offset = 0.0
        for i, seg in enumerate(prepared.segments):
            prepared.segments[i] = dataclasses.replace(seg, play_offset=play_offset)
            play_offset += seg.duration
        prepared.duration = prepared.segments[-1].end
        return moved

    # -- live games -------------------------------------------------------------

    def _maybe_start_game(self, at: float) -> None:
        if self.part_index >= len(self.parts):
            return
        part = self.parts[self.part_index]
        self.timeline._ensure_resolved()
        timing = self.clip.timings[part.segment]
        if timing is None:
            return
        start = timing.global_at(part.begin) if part.begin < timing.compiled_end else timing.end
        if at < start - 1e-9:
            return
        self.game = part
        sim = part.simulation
        sim.held, sim.pressed, sim.time = set(), [], 0.0
        self._prepared.evaluate(part.begin)  # Python signals: the state the game starts from
        self.watched = _watched_signals(self._prepared.roots)
        self.watched_items = list(self.watched.items())
        self.versions = {key: s.version for key, s in self.watched_items}
        self._start_values = {key: s.value for key, s in self.watched_items}
        self._game_anchor = (part.anchor_count - 1) * ORDER_STRIDE if part.anchor_count else None
        self._new_chunk()

    def _new_chunk(self) -> None:
        self.chunk_base = self.game.simulation.time
        self.chunk_times = [0.0]
        self.chunk_values: dict[int, list[Any]] = {}
        self.chunk_start = {key: s.value for key, s in self.watched_items}
        self.chunk_ticks_done = 0

    def _step_game(self, at: float) -> None:
        sim = self.game.simulation
        sim.step(sim.dt)
        sim.time += sim.dt
        self.chunk_ticks_done += 1
        self._keyframe()
        if sim.until is not None and sim.until():
            self._game_end_requested = True
        elif self.chunk_ticks_done >= self.chunk_ticks:
            self._close_chunk()

    def _keyframe(self) -> None:
        """Record every watched signal changed since the last keyframe (every tick)."""
        n = len(self.chunk_times)
        self.chunk_times.append(self.game.simulation.time - self.chunk_base)
        for key, signal in self.watched_items:
            if signal.version != self.versions[key]:
                self.versions[key] = signal.version
                values = self.chunk_values.get(key)
                if values is None:
                    values = self.chunk_values[key] = [self.chunk_start[key]] * n
                values.append(signal.value)
        for values in self.chunk_values.values():
            if len(values) <= n:
                values.append(values[-1])

    def _close_chunk(self) -> None:
        times, values = self.chunk_times, self.chunk_values
        if len(times) > 1 and values:
            chunk = RecordedChunk(times, {key: (self.watched[key], v) for key, v in values.items()})
            placement = Placement(chunk, self.game.begin + self.chunk_base, times[-1], self._allocate(self._game_anchor), linear)
            for index, key in enumerate(values):
                track = self.compiler.tracks.get(key)
                if track is None:
                    track = self.compiler.tracks[key] = SignalTrack(self.watched[key])
                    track.base = self._start_values[key]
                    self._prepared.tracks.append(track)
                    self._rebuild = True
                entry = Entry(placement, Change.ABSOLUTE, track, index, values[key][0])
                placement.entries.append(entry)
                track.entries.insert(bisect.bisect_right([e.placement.order for e in track.entries], placement.order), entry)
                self._dirty.add(track)
            bisect.insort(self.compiler.placements, placement, key=lambda p: p.order)
        self._new_chunk()

    def _end_game(self, at: float) -> None:
        self._game_end_requested = False
        part, sim, prepared = self.game, self.game.simulation, self._prepared
        self._close_chunk()
        k = part.segment
        segment = prepared.segments[k]
        prepared.segments[k] = dataclasses.replace(segment, duration=max(segment.duration, part.begin + sim.time - segment.offset))
        self._open_gap_after(k, exclude={id_of(p) for p in self.compiler.placements if isinstance(p.animation, RecordedChunk)})
        refresh(self.compiler.placements)  # the static code after the game continues from its final state
        self._rebuild = True
        self.game = None
        self.part_index += 1
        self.timeline.fire(f"{part.name}:end", at)
        handlers = self.handlers.get(f"{part.name}:end", [])
        if handlers:
            self._fragment(at, lambda: [call_handler(h, None) for h in handlers])

    # -- plan sync --------------------------------------------------------------

    def _sync_plan(self) -> None:
        prepared = self._prepared
        if self._rebuild:
            prepared._plan = None
            self._rebuild = False
            self._dirty.clear()
            return
        if prepared._plan is None or not self._dirty:
            self._dirty.clear()
            return
        plan = prepared._plan
        placements = {id_of(e.placement): e.placement for t in self._dirty for e in t.entries}
        contributions = {}
        for placement in placements.values():
            planned = placement.animation.planned_contributions()
            callback = None
            if any(form is None for form in planned):
                callback = plan.evaluator.add_callback(placement.animation, tuple(e.start_value for e in placement.entries))
            contributions[placement.order] = [
                plan_module._contribution(f) if f is not None else ("python", callback, i) for i, f in enumerate(planned)
            ]
        for track in self._dirty:
            entries = [plan_module._entry(e, contributions[e.placement.order][e.index]) for e in track.entries]
            plan.evaluator.add_track(plan.slot(track.signal), track.base, entries)
        self._dirty.clear()


def id_of(placement: Placement) -> int:
    """Placements are identified by their unique order (never id())."""
    return placement.order
