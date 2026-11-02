"""Prototype: Presentation, PresentationRunner, Performance, Player.

Built on the fragments prototype (../fragments/runner.py: ReactiveScene,
SceneRunner, Input) and the real manimx Timeline/Clip/Segment.

New names (prototype only): Presentation, PresentationRunner, Performance,
PerformanceEvent, Visit, Player, Excursion, offline_timeline,
speaker_notes, presenter_view, click_holds.

Clocks. The presentation has one global clock (``now``). Every slide has a
local clock that only runs while the slide is shown; its SceneRunner lives
on that local clock, so its Log and recorded inputs are in local time.
A Visit maps one stretch of a slide's local clock to global time.

Back (decision). Time only moves forward. ``back`` appends a back-step and
shows the previous slide at its Log's end: its local clock jumps forward to
the end of its live clip (every click of it fired already, since ``next``
only leaves a slide when no click hold is left).

Forward again (decision). Re-entering a slide continues where it was left:
its local clock was paused while hidden, so the audience sees exactly the
state it last saw and the slide goes on live from there (animations left
mid-way finish, handlers keep working). Nothing is replayed or skipped.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fragments"))

from runner import CLICK, Input, ReactiveScene, SceneRunner  # noqa: E402

from manimx.animation import Scene, Timeline  # noqa: E402
from manimx.animation.audio import Sound  # noqa: E402
from manimx.animation.scene import Segment  # noqa: E402
from manimx.animation.timing import NEVER, AudioClip  # noqa: E402


class Presentation(Scene):
    """A scene whose construct() returns its slides (ReactiveScene instances)."""

    def slides(self) -> list[ReactiveScene]:
        """Fresh slide instances (call again for fresh copies)."""
        return list(self.construct())


def speaker_notes(slide: ReactiveScene) -> str:
    """The slide class's own docstring (not an inherited one)."""
    return inspect.cleandoc(type(slide).__dict__.get("__doc__") or "")


def click_holds(runner: SceneRunner) -> int:
    """How many next_click holds the slide's Log has so far."""
    return sum(1 for s in runner.prepared.segments if s.waits_for and s.waits_for.startswith(CLICK + ":"))


def offline_timeline(presentation: type[Presentation]) -> Timeline:
    """The presentation without a performance: every slide prepared offline
    (next_click waits its ``offline`` seconds), one clip after another."""
    timeline = Timeline()
    start = 0.0
    for slide in presentation().slides():
        clip = timeline.add(slide.prepare(), start=start, name=type(slide).__name__)
        start = clip.end
    return timeline


@dataclass
class Visit:
    """One stretch in which a slide was shown."""

    slide: int
    start: float
    """Global time it was entered."""
    local_start: float
    end: float | None = None
    local_end: float | None = None


@dataclass(frozen=True)
class PerformanceEvent:
    """Something that happened, on the global clock."""

    time: float
    kind: str
    """"slide" (entered), "click", "next" (left forward), "back", "input"."""
    slide: int
    name: str = ""
    value: object = None


@dataclass
class Performance:
    """What a PresentationRunner recorded."""

    presentation: type[Presentation]
    slide_names: list[str]
    notes: list[str]
    visits: list[Visit]
    events: list[PerformanceEvent]
    inputs: list[list[Input]]
    """Per slide, its runner's inputs in local time (replayable)."""
    local_ends: list[float]
    """Per slide, how far its local clock ran."""
    logs: list
    """Per slide, its grown PreparedScene (None if never shown)."""
    audio: Sound | None
    duration: float

    def visit_at(self, t: float) -> Visit:
        for visit in self.visits:
            if visit.start <= t < visit.end:
                return visit
        return self.visits[-1]

    def replay_slide(self, k: int, until: float) -> SceneRunner:
        """A fresh SceneRunner of slide ``k`` with its inputs replayed up to local ``until``."""
        runner = SceneRunner(self.presentation().slides()[k])
        runner.replay([item for item in self.inputs[k] if item.time <= until], until=until)
        return runner

    def timeline(self) -> Timeline:
        """An ordinary Timeline: one Clip per Visit (holds included), plus
        the raw audio as an AudioClip. See visit_segments."""
        timeline = Timeline()
        for number, visit in enumerate(self.visits):
            runner = self.replay_slide(visit.slide, self.local_ends[visit.slide])
            prepared = runner.prepared
            prefix = f"{self.slide_names[visit.slide]}#{number}"
            segments, fires = visit_segments(prepared.segments, runner.clip, visit, prefix)
            prepared.segments = segments
            prepared.duration = segments[-1].end
            timeline.add(prepared, start=visit.start, name=prefix)
            for event, time in fires.items():
                timeline.fire(event, time)
        if self.audio is not None:
            timeline.audio_clips.append(AudioClip(self.audio, name="performance audio"))
            timeline.audio_changed()
        return timeline


def visit_segments(segments: list[Segment], live_clip, visit: Visit, prefix: str) -> tuple[list[Segment], dict[str, float]]:
    """The segments a visit's clip plays: each original segment cut to the
    part shown during the visit, its event renamed ``<prefix>:seg<j>`` and
    fired at the global time it started; a last zero-length segment holds
    until ``<prefix>:leave`` (the visit's end). The first piece starts at
    the clip start, so a visit that begins inside a hold starts with a
    zero-length piece at the hold. Emits and cues are dropped (they would be
    global events); sounds starting inside a piece are kept."""
    live_clip.timeline._ensure_resolved()
    timings = live_clip.timings
    l0, l1 = visit.local_start, visit.local_end
    shift = visit.start - l0  # local -> global
    starts = [timing.start for timing in timings if timing is not None]
    first = max(j for j, s in enumerate(starts) if s <= l0 + 1e-12)
    pieces: list[Segment] = []
    fires: dict[str, float] = {}
    for j in range(first, len(starts)):
        timing, segment = timings[j], segments[j]
        if j > first and timing.start >= l1 - 1e-12:
            break
        a = timing.compiled_at(min(max(l0, timing.start), timing.end))
        b = timing.compiled_at(min(l1, timing.end))
        waits = None
        if j > first:
            waits = f"{prefix}:seg{j}"
            fires[waits] = timing.start + shift
        sounds = tuple(
            dataclasses.replace(s, time=segment.offset + s.time - a) for s in segment.sounds if a <= segment.offset + s.time <= b
        )
        pieces.append(
            Segment(len(pieces), a, b - a, waits, (), segment.play_offset + (a - segment.offset), (), sounds)
        )
    last = pieces[-1]
    leave = f"{prefix}:leave"
    fires[leave] = visit.end
    pieces.append(Segment(len(pieces), last.end, 0.0, leave, (), last.play_offset + last.duration))
    return pieces, fires


class PresentationRunner:
    """Runs slides one after another on one global clock and routes inputs."""

    def __init__(self, presentation: type[Presentation]) -> None:
        self.presentation = presentation
        self.slides = presentation().slides()
        self.names = [type(s).__name__ for s in self.slides]
        self.runners: list[SceneRunner | None] = [None] * len(self.slides)
        self.local_now = [0.0] * len(self.slides)
        self.now = 0.0
        self.current = 0
        self.visits: list[Visit] = []
        self.events: list[PerformanceEvent] = []
        self._enter(0, to_end=False)

    def runner(self, k: int | None = None) -> SceneRunner:
        k = self.current if k is None else k
        if self.runners[k] is None:
            self.runners[k] = SceneRunner(self.slides[k])
        return self.runners[k]

    # -- the clock and inputs ---------------------------------------------------

    def advance_to(self, t: float) -> None:
        if t < self.now:
            raise ValueError("time only moves forward")
        self.local_now[self.current] += t - self.now
        self.runner().advance_to(self.local_now[self.current])
        self.now = t

    def next(self, t: float) -> None:
        """A click inside the slide if it still has a click hold, else the next slide."""
        self.advance_to(t)
        runner = self.runner()
        if runner.clicks_fired < click_holds(runner):
            self._record("click", CLICK)
            self._to_runner(CLICK)
        elif self.current + 1 < len(self.slides):
            self._record("next")
            self._leave()
            self._enter(self.current + 1, to_end=False)
        else:
            self._record("next")  # past the last slide: nothing happens

    def back(self, t: float) -> None:
        self.advance_to(t)
        self._record("back")
        if self.current > 0:
            self._leave()
            self._enter(self.current - 1, to_end=True)

    def input(self, name: str, t: float, value: object = None) -> None:
        """A widget or handler input (key, slider, button) for the current slide."""
        self.advance_to(t)
        self._record("input", name, value)
        self._to_runner(name, value)

    def finish(self, t: float, audio: Sound | None = None) -> Performance:
        self.advance_to(t)
        self._leave()
        inputs = [[] if r is None else list(r.recorded) for r in self.runners]
        logs = [None if r is None else r.prepared for r in self.runners]
        notes = [speaker_notes(s) for s in self.slides]
        return Performance(
            self.presentation, self.names, notes, self.visits, self.events, inputs, list(self.local_now), logs, audio, t
        )

    # -- inside ------------------------------------------------------------------

    def _to_runner(self, name: str, value: object = None) -> None:
        local = self.local_now[self.current]
        runner = self.runner()
        runner.input(name, local, value)
        runner.advance_to(local)

    def _record(self, kind: str, name: str = "", value: object = None) -> None:
        self.events.append(PerformanceEvent(self.now, kind, self.current, name, value))

    def _leave(self) -> None:
        visit = self.visits[-1]
        visit.end, visit.local_end = self.now, self.local_now[self.current]

    def _enter(self, k: int, to_end: bool) -> None:
        self.current = k
        runner = self.runner(k)
        if to_end:  # back: the slide's Log end
            end = runner.clip.end
            if end != NEVER and end > self.local_now[k]:
                self.local_now[k] = end
                runner.advance_to(end)
        self.visits.append(Visit(k, self.now, self.local_now[k]))
        self._record("slide")


# -- presenter view ---------------------------------------------------------------


def presenter_view(performance_or_runner, t: float | None = None) -> dict:
    """Plain data for the presenter window: current and next slide, notes, elapsed."""
    if isinstance(performance_or_runner, PresentationRunner):
        runner = performance_or_runner
        k, names, now = runner.current, runner.names, runner.now
        notes = [speaker_notes(s) for s in runner.slides]
        entered = runner.visits[-1].start
    else:
        performance = performance_or_runner
        visit = performance.visit_at(t)
        k, names, now, notes, entered = visit.slide, performance.slide_names, t, performance.notes, visit.start
    return {
        "current": names[k],
        "next": names[k + 1] if k + 1 < len(names) else None,
        "notes": notes[k],
        "elapsed": now,
        "on_slide": now - entered,
        "slide": k + 1,
        "slides": len(names),
    }


# -- player and excursion ------------------------------------------------------------


@dataclass
class Excursion:
    """A fork of one slide at a paused time: new inputs go here, never into the Performance."""

    slide: int
    runner: SceneRunner
    local: float

    def input(self, name: str, dt: float, value: object = None) -> None:
        self.local += dt
        self.runner.input(name, self.local, value)
        self.runner.advance_to(self.local)


@dataclass
class Player:
    """Plays a Performance's Timeline; pausing may start an Excursion."""

    performance: Performance
    timeline: Timeline = field(init=False)
    time: float = 0.0
    excursion: Excursion | None = None

    def __post_init__(self) -> None:
        self.timeline = self.performance.timeline()

    def frame_at(self, t: float):
        return self.timeline.frame_at(t)

    def pause(self, t: float) -> Excursion:
        """Fork the slide shown at ``t``: a fresh SceneRunner replaying its recorded inputs up to then."""
        self.time = t
        visit = self.performance.visit_at(t)
        local = visit.local_start + (t - visit.start)
        self.excursion = Excursion(visit.slide, self.performance.replay_slide(visit.slide, local), local)
        return self.excursion

    def resume(self) -> float:
        """Discard the excursion: the state is the Performance at the paused time again."""
        self.excursion = None
        return self.time


__all__ = [
    "Excursion",
    "Performance",
    "PerformanceEvent",
    "Player",
    "Presentation",
    "PresentationRunner",
    "Visit",
    "click_holds",
    "offline_timeline",
    "presenter_view",
    "speaker_notes",
    "visit_segments",
]
