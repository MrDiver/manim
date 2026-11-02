"""Presentation, Performance, Player (design.md §3.5), with the §6 gaps 1–3 fixed.

Visit clips (gaps 1–3). ``Performance.timeline()`` makes ONE Clip per
Visit from the slide's recorded Log (no replay). Its scene is a new
PreparedScene that shares the Log's tracks, placements, roots and plan
(``_plan`` is the Log's plan), with its own segments:

* a *content piece* per stretch where the slide's live clip ran, cut to
  the visit, carrying that stretch's emits, cues and sounds (times made
  relative to the piece; a sound that started before the visit gets a
  negative time, so ``Clip.placed_sounds`` plays it on from where it was);
* a *hold piece* per stretch where the live clip held (a click hold, the
  Log's end): HOLD_EPS of compiled time at the held point, stretched to the
  hold's length by the clip's per-segment scale.

Every piece after the first waits for ``<visit>:<n>``, which the piece
before emits at its own end. Emits are placed through the clip's time map,
so ``Clip.move`` moves the whole visit and ``set_scale`` of any piece
pushes the rest back.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field

from manimx.animation import Scene as _Scene
from manimx.animation import Timeline
from manimx.animation.audio import Sound
from manimx.animation.scene import Emit, PreparedScene, Segment
from manimx.animation.timing import NEVER, AudioClip, Clip

from .clock import VirtualClock
from .runner import Input, SceneRunner
from .scene import CLICK

HOLD_EPS = 1e-9


class Presentation(_Scene):
    """construct() returns the slides (fresh scene instances)."""

    def slides(self) -> list:
        return list(self.construct())


def speaker_notes(slide) -> str:
    return inspect.cleandoc(type(slide).__dict__.get("__doc__") or "")


def offline_timeline(presentation: type[Presentation]) -> Timeline:
    """No Performance: next_click waits its offline seconds, games take no
    time, slides play one after another."""
    timeline = Timeline()
    start = 0.0
    for slide in presentation().slides():
        start = timeline.add(slide.prepare(), start=start, name=type(slide).__name__).end
    return timeline


@dataclass
class Visit:
    slide: int
    start: float
    local_start: float
    end: float | None = None
    local_end: float | None = None


@dataclass(frozen=True)
class PerformanceEvent:
    time: float
    kind: str
    """"slide", "click", "next", "back", "input"."""
    slide: int
    name: str = ""
    value: object = None


@dataclass
class Performance:
    presentation: type[Presentation]
    slide_names: list[str]
    notes: list[str]
    visits: list[Visit]
    events: list[PerformanceEvent]
    inputs: list[list[tuple]]
    """Per slide, its runner's (tick, name, value) inputs (local clock)."""
    logs: list[PreparedScene | None]
    """Per slide, the Log recorded live."""
    live_clips: list[Clip | None]
    """Per slide, its live clip (local time -> compiled time)."""
    audio: Sound | None
    duration: float

    def visit_at(self, t: float) -> Visit:
        for visit in self.visits:
            if visit.start <= t < visit.end:
                return visit
        return self.visits[-1]

    def replay_slide(self, k: int, until: float) -> SceneRunner:
        runner = SceneRunner(self.presentation().slides()[k], VirtualClock())
        runner.replay(self.inputs[k], until)
        return runner

    def timeline(self) -> Timeline:
        timeline = Timeline()
        for number, visit in enumerate(self.visits):
            prefix = f"{self.slide_names[visit.slide]}#{number}"
            scene, scales = visit_scene(self.logs[visit.slide], self.live_clips[visit.slide], visit, prefix)
            timeline.add(scene, start=visit.start, name=prefix, scales=scales)
        if self.audio is not None:
            timeline.audio_clips.append(AudioClip(self.audio, name="performance audio"))
            timeline.audio_changed()
        return timeline


def visit_scene(log: PreparedScene, live: Clip, visit: Visit, prefix: str) -> tuple[PreparedScene, dict[int, float]]:
    live.timeline._ensure_resolved()
    l0, l1 = visit.local_start, visit.local_end
    timings = [t for t in live.timings if t is not None]
    # (kind, local start, local end, compiled start, compiled end, original segment)
    stretches = []
    for i, timing in enumerate(timings):
        stretches.append(("run", timing.start, timing.end, timing, log.segments[timing.index]))
        hold_end = timings[i + 1].start if i + 1 < len(timings) else NEVER
        stretches.append(("hold", timing.end, hold_end, timing, None))
    pieces: list[Segment] = []
    scales: dict[int, float] = {}

    def add(offset, duration, emits=(), cues=(), sounds=()):
        n = len(pieces)
        waits = f"{prefix}:{n}" if n else None
        if pieces:  # the piece before emits this one's start at its end
            last = pieces[-1]
            pieces[-1] = Segment(last.index, last.offset, last.duration, last.waits_for,
                                 last.emits + (Emit(waits, last.duration),), last.play_offset, last.cues, last.sounds)
        play = sum(p.duration for p in pieces)
        pieces.append(Segment(n, offset, duration, waits, tuple(emits), play, tuple(cues), tuple(sounds)))
        return n

    def add_hold(at, length):
        # (at + d) - at is exact for this d, so the segment's compiled
        # length times its scale gives the hold's length to the last bit.
        d = ((at + HOLD_EPS) - at)
        n = add(at, d)
        scales[n] = length / (pieces[n].end - pieces[n].offset)
        return n

    for kind, s, e, timing, segment in stretches:
        a, b = max(s, l0), min(e, l1)
        if b - a <= 1e-9:
            continue
        if kind == "hold":
            n = add_hold(timing.compiled_end, b - a)
            continue
        ca, cb = timing.compiled_at(a), timing.compiled_at(b)
        rel = lambda x: segment.offset + x - ca  # noqa: E731  (segment time -> piece time)
        emits = [Emit(m.event, rel(m.time)) for m in segment.emits if ca - 1e-12 <= segment.offset + m.time <= cb + 1e-12]
        from manimx.animation.scene import Cue

        cues = [Cue(c.name, rel(c.time)) for c in segment.cues if ca - 1e-12 <= segment.offset + c.time <= cb + 1e-12]
        sounds = []
        for sound in segment.sounds:
            at = segment.offset + sound.time
            if ca <= at <= cb or (not pieces and at < ca and at + sound.sound.duration > ca):
                sounds.append(type(sound)(sound.sound, rel(sound.time), sound.volume))
        add(ca, cb - ca, emits, cues, sounds)
    if not pieces:
        add_hold(log.duration, max(l1 - l0, HOLD_EPS))
    scene = PreparedScene(pieces[-1].end, log.tracks, log.roots, log.time, log.camera, log.placements, pieces, log.backend)
    scene._plan = log.plan
    return scene, scales


class PresentationRunner:
    """Slides on one presentation clock; each slide's clock runs only while shown."""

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
            self.runners[k] = SceneRunner(self.slides[k], VirtualClock())
        return self.runners[k]

    def advance(self, to: float) -> None:
        if to < self.now - 1e-12:
            raise ValueError("time only moves forward")
        self.local_now[self.current] += to - self.now
        self.now = to
        self.runner().advance(to=self.local_now[self.current])

    def next(self, t: float) -> None:
        self.advance(t)
        runner = self.runner()
        if runner.clicks_fired < runner.click_holds():
            self._record("click", CLICK)
            self._send(CLICK)
        elif self.current + 1 < len(self.slides):
            self._record("next")
            self._leave()
            self._enter(self.current + 1, to_end=False)
        else:
            self._record("next")

    def back(self, t: float) -> None:
        self.advance(t)
        self._record("back")
        if self.current > 0:
            self._leave()
            self._enter(self.current - 1, to_end=True)

    def send(self, item: Input, t: float) -> None:
        self.advance(t)
        self._record("input", item.name, item.value)
        self._send(item.name, item.value)

    def finish(self, t: float, audio: Sound | None = None) -> Performance:
        self.advance(t)
        self._leave()
        for r in self.runners:
            if r is not None:
                r.flush()
        return Performance(
            self.presentation, self.names, [speaker_notes(s) for s in self.slides], self.visits, self.events,
            [[] if r is None else list(r.inputs) for r in self.runners],
            [None if r is None else r.prepared for r in self.runners],
            [None if r is None else r.clip for r in self.runners], audio, t,
        )

    def _send(self, name: str, value: object = None) -> None:
        self.runner().send(Input(name, value))  # runs on the slide's next tick

    def _record(self, kind: str, name: str = "", value: object = None) -> None:
        self.events.append(PerformanceEvent(self.now, kind, self.current, name, value))

    def _leave(self) -> None:
        visit = self.visits[-1]
        visit.end, visit.local_end = self.now, self.local_now[self.current]
        self.runner().flush()

    def _enter(self, k: int, to_end: bool) -> None:
        self.current = k
        runner = self.runner(k)
        if to_end:
            end = runner.clip.end
            if end != NEVER and end > self.local_now[k]:
                self.local_now[k] = end
                runner.advance(to=end)
        self.visits.append(Visit(k, self.now, self.local_now[k]))
        self._record("slide")


def presenter_view(source, t: float | None = None) -> dict:
    if isinstance(source, PresentationRunner):
        k, names, now = source.current, source.names, source.now
        notes = [speaker_notes(s) for s in source.slides]
        entered = source.visits[-1].start
    else:
        visit = source.visit_at(t)
        k, names, now, notes, entered = visit.slide, source.slide_names, t, source.notes, visit.start
    return {"current": names[k], "next": names[k + 1] if k + 1 < len(names) else None, "notes": notes[k],
            "elapsed": now, "on_slide": now - entered, "slide": k + 1, "slides": len(names)}


@dataclass
class Excursion:
    """A fork of one slide at a paused time; never touches the Performance."""

    slide: int
    runner: SceneRunner
    local: float

    def send(self, item: Input) -> None:
        self.runner.send(item)

    def advance(self, dt: float) -> None:
        self.local += dt
        self.runner.advance(to=self.local)


@dataclass
class Player:
    performance: Performance
    timeline: Timeline = field(init=False)
    time: float = 0.0
    excursion: Excursion | None = None

    def __post_init__(self) -> None:
        self.timeline = self.performance.timeline()

    def frame_at(self, t: float):
        return self.timeline.frame_at(t)

    def pause(self, t: float) -> Excursion:
        self.time = t
        visit = self.performance.visit_at(t)
        local = visit.local_start + (t - visit.start)
        self.excursion = Excursion(visit.slide, self.performance.replay_slide(visit.slide, local), local)
        return self.excursion

    def play(self) -> float:
        self.excursion = None
        return self.time
