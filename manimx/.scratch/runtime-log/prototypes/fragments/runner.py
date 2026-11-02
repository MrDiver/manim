"""Prototype: "compile static, react with fragments".

construct() runs once, as today (Scene.prepare). A SceneRunner then takes
timestamped inputs on a clock. Handlers registered in construct()
(ReactiveScene.on, ReactiveScene.every_tick) run at "now" with the normal
authoring API; what they place is a fragment that is inserted into the
scene's Log (the growing PreparedScene).

New names (prototype only): ReactiveScene, ReactiveScene.on,
ReactiveScene.every_tick, ReactiveScene.next_click, FragmentCompiler,
SceneRunner, Input, offline_click_events, log_of.

Rule for fragments vs later static placements (FINDINGS.md, "the rule"):
a fragment is inserted into authoring order at "now": it composes after
every placement that started at or before now, and before every placement
that starts later. Static code after now still happens as written, starting
from wherever the fragment left the signal.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from manimx.animation import Scene, Timeline
from manimx.animation import plan as plan_module
from manimx.animation.authoring import _active
from manimx.animation.scene import SEGMENT_GAP, PreparedScene, SceneCompiler
from manimx.animation.signals.signal_tracks import refresh

CLICK = "click"


class FragmentCompiler(SceneCompiler):
    """A SceneCompiler that stays alive after construct() to compile fragments.

    While a fragment compiles, authoring reads see the value at the cursor
    ("now"), not the value after the whole static scene."""

    fragment_mode = False

    def current_value(self, signal):
        track = self.tracks.get(signal.id)
        if self.fragment_mode and track is not None:
            return track.value_at(self.cursor)
        return super().current_value(signal)


class ReactiveScene(Scene):
    """A Scene whose construct() may register handlers for live inputs."""

    live = False
    """Set by SceneRunner before prepare: next_click holds for a click."""

    def __init__(self) -> None:
        super().__init__()
        self.handlers: dict[str, list[Callable]] = {}
        self.tick_handlers: list[Callable] = []
        self.clicks = 0
        self.kept_compiler: FragmentCompiler | None = None

    def on(self, name: str, handler: Callable) -> None:
        """Run ``handler(value)`` at "now" whenever input ``name`` arrives."""
        self.handlers.setdefault(name, []).append(handler)

    def every_tick(self, handler: Callable) -> None:
        """Run ``handler(tick, inputs)`` on each tick of the runner's grid."""
        self.tick_handlers.append(handler)

    def next_click(self, offline: float = 1.0) -> None:
        """Live: hold until the next click (wait_for "click:<n>"). Offline:
        wait ``offline`` seconds; see offline_click_events for the other path."""
        if self.live:
            self.wait_for(f"{CLICK}:{self.clicks}")
            self.clicks += 1
        else:
            self.wait(offline)

    def _prepare(self) -> PreparedScene:
        # Scene._prepare, with a FragmentCompiler that is kept afterwards.
        compiler = FragmentCompiler(self.time)
        compiler.timeline_signals.update(signal.id for signal in self._camera.signals())
        self._compiler = compiler
        token = _active.set(compiler)
        try:
            self.construct()
        finally:
            _active.reset(token)
            self._compiler = None
        prepared = compiler.finish(self.time, self._camera)
        prepared.backend = self.backend
        nodes = {node.uid: node for root in prepared.roots for node in root.family()}
        if any([node.after_prepare(prepared) for node in nodes.values()]):
            prepared.refresh()
        self.kept_compiler = compiler
        return prepared


class ClickScene(ReactiveScene):
    """next_click as a hold even offline: clicks become fired events."""

    live = True


def offline_click_events(prepared: PreparedScene, offline: float = 1.0) -> dict[str, float]:
    """Offline path B: every click fires ``offline`` seconds after its hold
    begins (clip at global 0, speed 1)."""
    events = {}
    time = 0.0
    for segment in prepared.segments:
        if segment.waits_for is not None and segment.waits_for.startswith(CLICK + ":"):
            time += offline
            events[segment.waits_for] = time
        time += segment.duration
    return events


@dataclass(frozen=True)
class Input:
    name: str
    time: float
    value: object = None


class SceneRunner:
    """Runs a prepared ReactiveScene live on a clock (virtual in tests)."""

    def __init__(self, scene: ReactiveScene, tick_rate: float | None = None, incremental: bool = True) -> None:
        scene.live = True
        self.scene = scene
        self.prepared = scene.prepare()
        self.compiler = scene.kept_compiler
        self.timeline = Timeline(live=True)
        self.clip = self.timeline.add(self.prepared)
        self.dt = None if tick_rate is None else 1.0 / tick_rate
        self.tick = 0
        """Next tick to run."""
        self.now = 0.0
        self.pending: list[Input] = []
        self.recorded: list[Input] = []
        self.clicks_fired = 0
        self.incremental = incremental
        self.plan_rebuilds = 0

    # -- inputs and the clock --------------------------------------------------

    def input(self, name: str, time: float, value: object = None) -> None:
        if time < self.now:
            raise ValueError("inputs arrive in time order, not before now")
        self.pending.append(Input(name, time, value))
        self.pending.sort(key=lambda item: item.time)
        self.recorded.append(Input(name, time, value))

    def replay(self, inputs: list[Input], until: float) -> None:
        for item in inputs:
            self.input(item.name, item.time, item.value)
        self.advance_to(until)

    def advance_to(self, t: float) -> None:
        """Move the clock to ``t``, running inputs and ticks on the way."""
        if self.dt is None:
            while self.pending and self.pending[0].time <= t:
                item = self.pending.pop(0)
                self._handle(item, item.time)
        else:
            while self.tick * self.dt <= t + 1e-12:
                at = self.tick * self.dt
                # Inputs are stamped onto the first tick at or after them.
                arrived = []
                while self.pending and math.ceil(self.pending[0].time / self.dt - 1e-9) <= self.tick:
                    arrived.append(self.pending.pop(0))
                for item in arrived:
                    self._handle(item, at)
                if self.scene.tick_handlers:
                    tick = self.tick
                    self._fragment(at, lambda: [h(tick, arrived) for h in self.scene.tick_handlers])
                self.tick += 1
        self.now = t

    def _handle(self, item: Input, at: float) -> None:
        if item.name == CLICK:
            event = f"{CLICK}:{self.clicks_fired}"
            self.clicks_fired += 1
            self.timeline.fire(event, at)
        handlers = self.scene.handlers.get(item.name, [])
        if handlers:
            self._fragment(at, lambda: [h(item.value) for h in handlers])

    # -- fragments --------------------------------------------------------------

    def compiled_now(self, g: float) -> tuple[int, float]:
        """(segment index, compiled time) shown at global time ``g``; past a
        segment's end (a hold), compiled time runs on beyond it, so a
        fragment placed there extends the segment over the hold."""
        self.timeline._ensure_resolved()
        timings = [t for t in self.clip.timings if t is not None and t.start <= g]
        timing = timings[-1]
        if g < timing.end:
            return timing.index, timing.compiled_at(g)
        scale = self.clip.scales.get(timing.index, 1.0)
        return timing.index, timing.compiled_end + (g - timing.end) / scale

    def _fragment(self, g: float, body: Callable[[], object]) -> None:
        prepared, compiler = self.prepared, self.compiler
        k, now = self.compiled_now(g)
        segment = prepared.segments[k]
        before = len(compiler.placements)
        signal_count = len(compiler.tracks)
        root_count = len(compiler.roots)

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
            for running in list(compiler.running):  # started and not stopped: end with the fragment
                compiler._end(running, compiler.cursor)
        finally:
            _active.reset(token)
            self.scene._compiler = None
            compiler.fragment_mode = False

        new = compiler.placements[before:]
        if not new and not compiler.segment_emits and not compiler.segment_sounds:
            return
        end = max([compiler.cursor, *(p.end for p in new)])
        moved = self._extend_segment(k, end, compiler, before)
        lowest = self._insert_in_authoring_order(new, now)
        changed = [p for p in compiler.placements if p.order >= lowest]
        if moved:
            refresh(compiler.placements)
        else:
            refresh(changed)
        prepared.placements = list(compiler.placements)
        new_signals = len(compiler.tracks) != signal_count or len(compiler.roots) != root_count
        if new_signals:
            prepared.tracks = list(compiler.tracks.values())
            prepared.roots = list(compiler.roots)
        self._update_plan(changed, rebuild=moved or new_signals or not self.incremental)
        self.timeline._dirty = True

    def _extend_segment(self, k: int, end: float, compiler: FragmentCompiler, before: int) -> bool:
        """Make segment ``k`` reach ``end`` and take the fragment's emits and
        sounds; opens the gap to later segments if needed. Returns whether
        later placements moved."""
        prepared = self.prepared
        segment = prepared.segments[k]
        duration = max(segment.duration, end - segment.offset)
        prepared.segments[k] = dataclasses.replace(
            segment,
            duration=duration,
            emits=segment.emits + tuple(compiler.segment_emits),
            sounds=segment.sounds + tuple(compiler.segment_sounds),
            cues=segment.cues + tuple(compiler.segment_cues),
        )
        moved = False
        if k + 1 < len(prepared.segments):
            need = prepared.segments[k].end + SEGMENT_GAP - prepared.segments[k + 1].offset
            if need > 0:
                after = prepared.segments[k + 1].offset
                for placement in compiler.placements[:before]:  # not the fragment itself
                    if placement.start >= after:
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

    def _insert_in_authoring_order(self, new: list, now: float) -> int:
        """Renumber so ``new`` sits right after the last placement that
        starts at or before ``now``; returns the first new order."""
        compiler = self.compiler
        old = compiler.placements[: len(compiler.placements) - len(new)]
        anchor = max((p.order for p in old if p.start <= now + 1e-12), default=-1)
        count = len(new)
        for placement in old:
            if placement.order > anchor:
                placement.order += count
        for i, placement in enumerate(new):
            placement.order = anchor + 1 + i
        compiler.placements = sorted(compiler.placements, key=lambda p: p.order)
        if anchor + count < max(p.order for p in compiler.placements):  # something was after: re-sort touched tracks
            for track in {e.track for p in new for e in p.entries}:
                track.entries.sort(key=lambda e: e.placement.order)
        compiler.order = max(p.order for p in compiler.placements) + 1
        return anchor + 1

    def _update_plan(self, changed: list, rebuild: bool) -> None:
        prepared = self.prepared
        if prepared._plan is None:
            return
        if rebuild:
            prepared._plan = None
            self.plan_rebuilds += 1
            return
        # Incremental: the evaluator gets a replacement track for each
        # touched signal (added later, so it wins).
        plan = prepared._plan
        tracks = {e.track for p in changed for e in p.entries}
        placements = {e.placement for t in tracks for e in t.entries}
        contributions = {}
        for placement in placements:
            planned = placement.animation.planned_contributions()
            callback = None
            if any(form is None for form in planned):
                start_values = tuple(entry.start_value for entry in placement.entries)
                callback = plan.evaluator.add_callback(placement.animation, start_values)
            contributions[placement.order] = [
                plan_module._contribution(form) if form is not None else ("python", callback, i) for i, form in enumerate(planned)
            ]
        for track in tracks:
            entries = [plan_module._entry(e, contributions[e.placement.order][e.index]) for e in track.entries]
            plan.evaluator.add_track(plan.slot(track.signal), track.base, entries)


# -- the Log, for comparing runs ------------------------------------------------


def _plain(value) -> object:
    try:
        return repr(np.round(np.asarray(value, dtype=float), 9).tolist())  # repr: nan == nan
    except (TypeError, ValueError):
        return repr(value)


def log_of(prepared: PreparedScene, times: list[float]) -> tuple:
    """Placements (type, start, duration, target names) and every signal's
    value at ``times`` (via the plan); comparable across runs (names, no uids)."""
    placements = [
        (type(p.animation).__name__, round(p.start, 9), round(p.duration, 9), tuple(e.track.signal.name for e in p.entries))
        for p in sorted(prepared.placements, key=lambda p: p.order)
    ]
    plan = prepared.plan
    values = []
    for t in times:
        plan.evaluate(t)
        values.append(tuple(sorted((s.name, _plain(plan.value(s))) for s in plan.signals)))
    segments = [(s.offset, s.duration, s.waits_for) for s in prepared.segments]
    return placements, segments, values


__all__ = ["ClickScene", "FragmentCompiler", "Input", "ReactiveScene", "SceneRunner", "log_of", "offline_click_events"]
