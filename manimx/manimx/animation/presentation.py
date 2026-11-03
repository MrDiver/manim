"""Presentation and PresentationRunner (spec "Presentation", design §3.5).

A :class:`Presentation` is a scene whose ``construct()`` returns its
slides: ordinary scene instances, each of which also works on its own.

A :class:`PresentationRunner` drives a presentation on one clock (a
:class:`VirtualClock` unless given another). Every slide gets its own
:class:`SceneRunner`, created when the slide is first shown, on a local
clock that only runs while the slide is shown.

- ``next()`` releases the slide's next ``next_click`` hold; when every
  hold has been released it goes to the next slide.
- ``back()`` appends a back-step and shows the previous slide at the end
  of its Log: its local clock jumps forward to there. Time only moves
  forward, on the presentation clock and on every slide clock.
- Going forward again continues a slide where it was left (its clock was
  paused while hidden), so nothing is replayed or skipped.
- ``input()`` sends any other input to the current slide.

Decision: ``next()`` counts the ``NEXT`` inputs it has sent to a slide
instead of asking which holds were released, because an input only runs
on the slide runner's next tick; the count decides click or slide change
at once, and early ``NEXT`` inputs queue in the runner as before.

:func:`offline_timeline` renders a whole deck without a Performance: each
slide is prepared offline (``next_click`` waits its ``offline`` seconds)
and the slides become clips one after another. Every clip's events are
renamed ``<clip name>:<event>``, so clicks (``click:<n>`` counts per
scene) of two clips never share an event. A live part (``play_live``)
has no inputs offline, so its hold lasts 0 seconds there and nothing its
end handlers would play is rendered.
"""

from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .runner import NEXT, Clock, Input, SceneRunner, VirtualClock
from .scene import Scene
from .timing import Timeline

if TYPE_CHECKING:
    from ..renderer.config import Frame
    from ..robjects import RGroup


class Presentation(Scene):
    """A scene whose ``construct()`` returns its slides (scene instances)."""

    def construct(self) -> list[Scene]:  # type: ignore[override]
        raise NotImplementedError

    def slides(self) -> list[Scene]:
        """Fresh slide instances (each call makes new ones)."""
        return list(self.construct())


def speaker_notes(slide: Scene) -> str:
    """The slide class's own docstring (an inherited one does not count)."""
    return inspect.cleandoc(type(slide).__dict__.get("__doc__") or "")


def offline_timeline(presentation: type[Presentation]) -> Timeline:
    """The deck as one Timeline: every slide prepared offline, one clip
    after the other, each clip's events scoped to the clip's name."""
    timeline = Timeline()
    start = 0.0
    names: set[str] = set()
    for slide in presentation().slides():
        name = type(slide).__name__
        if name in names:
            name = f"{name}#{len(timeline.clips)}"
        names.add(name)
        runner = SceneRunner(slide, VirtualClock())
        prepared = runner.prepared
        games = {part.end_event for part in runner._compiler.live_parts}
        prepared.segments = [
            dataclasses.replace(
                segment,
                waits_for=None if segment.waits_for is None else f"{name}:{segment.waits_for}",
                offline=0.0 if segment.waits_for in games else segment.offline,
                emits=tuple(dataclasses.replace(emit, event=f"{name}:{emit.event}") for emit in segment.emits),
            )
            for segment in prepared.segments
        ]
        clip = timeline.add(prepared, start=start, name=name)
        timeline.resolve()
        start = clip.end
    return timeline


@dataclass
class Visit:
    """One stretch in which a slide was shown."""

    slide: int
    start: float
    """Presentation time it was entered."""
    local_start: float
    """The slide's clock when it was entered."""
    end: float | None = None
    local_end: float | None = None


@dataclass(frozen=True)
class PerformanceEvent:
    """Something that happened, on the presentation clock."""

    time: float
    kind: str
    """"slide" (entered), "click", "next" (left forward or past the end), "back", "input"."""
    slide: int
    name: str = ""
    value: Any = None


class PresentationRunner:
    """Runs a presentation's slides on one clock and routes the inputs."""

    def __init__(self, presentation: type[Presentation], clock: Clock | None = None) -> None:
        self.presentation = presentation
        self.clock = clock if clock is not None else VirtualClock()
        self.slides = presentation().slides()
        self.names = [type(slide).__name__ for slide in self.slides]
        self.notes = [speaker_notes(slide) for slide in self.slides]
        self.runners: list[SceneRunner | None] = [None] * len(self.slides)
        self.local_now = [0.0] * len(self.slides)
        """Per slide, how far its own clock has run."""
        self._nexts_sent = [0] * len(self.slides)
        self.now = 0.0
        """Presentation time."""
        self.current = 0
        self.visits: list[Visit] = []
        self.events: list[PerformanceEvent] = []
        self._enter(0, to_end=False)

    def runner(self, k: int | None = None) -> SceneRunner:
        """Slide ``k``'s runner (default: the current slide), made on first use."""
        k = self.current if k is None else k
        runner = self.runners[k]
        if runner is None:
            runner = self.runners[k] = SceneRunner(self.slides[k], VirtualClock())
        return runner

    def live_frame(self) -> RGroup:
        """The current slide at its clock's now."""
        return self.runner().live_frame()

    def live_view(self) -> Frame:
        """The current slide at its clock's now, through its camera."""
        return self.runner().live_view()

    # -- the clock and inputs -----------------------------------------------------

    def advance(self, to: float | None = None) -> None:
        """Move to presentation time ``to`` (default: the clock's now);
        only the current slide's clock runs."""
        t = self.clock.now() if to is None else float(to)
        if t < self.now:
            raise ValueError(f"time only moves forward (now {self.now}, asked {t})")
        if isinstance(self.clock, VirtualClock):
            self.clock.time = max(self.clock.time, t)
        self.local_now[self.current] += t - self.now
        self.now = t
        self.runner().advance(self.local_now[self.current])

    def next(self) -> None:
        """The slide's next click, or the next slide when no click is left."""
        k = self.current
        holds = sum(1 for segment in self.runner().prepared.segments if segment.offline is not None)
        if self._nexts_sent[k] < holds:
            self._nexts_sent[k] += 1
            self._record("click", NEXT)
            self._send(Input(NEXT))
        else:
            self._record("next")
            if k + 1 < len(self.slides):
                self._leave()
                self._enter(k + 1, to_end=False)

    def back(self) -> None:
        """Record a back-step and show the previous slide at its Log's end."""
        self._record("back")
        if self.current > 0:
            self._leave()
            self._enter(self.current - 1, to_end=True)

    def input(self, name: str, value: Any = None) -> None:
        """Any other input (a key, a widget value) for the current slide."""
        self._record("input", name, value)
        self._send(Input(name, value))

    # -- inside ---------------------------------------------------------------------

    def _send(self, item: Input) -> None:
        runner = self.runner()
        runner.send(item)
        runner.advance(self.local_now[self.current])

    def _record(self, kind: str, name: str = "", value: Any = None) -> None:
        self.events.append(PerformanceEvent(self.now, kind, self.current, name, value))

    def _leave(self) -> None:
        visit = self.visits[-1]
        visit.end, visit.local_end = self.now, self.local_now[self.current]

    def _enter(self, k: int, to_end: bool) -> None:
        self.current = k
        runner = self.runner(k)
        if to_end:
            # Every click of a slide left forward was released, so its Log
            # end is placed: the last segment's start plus its duration.
            segments = runner.prepared.segments
            starts = runner.segment_starts
            if len(starts) == len(segments):
                end = starts[-1] + segments[-1].duration
                if end > self.local_now[k]:
                    self.local_now[k] = end
        runner.advance(self.local_now[k])
        self.visits.append(Visit(k, self.now, self.local_now[k]))
        self._record("slide")


def presenter_view(runner: PresentationRunner) -> dict[str, Any]:
    """Plain data for the presenter view: current and next slide, notes, elapsed time."""
    k = runner.current
    return {
        "current": runner.names[k],
        "next": runner.names[k + 1] if k + 1 < len(runner.names) else None,
        "notes": runner.notes[k],
        "elapsed": runner.now,
        "on_slide": runner.now - runner.visits[-1].start,
        "slide": k + 1,
        "slides": len(runner.names),
    }


__all__ = [
    "PerformanceEvent",
    "Presentation",
    "PresentationRunner",
    "Visit",
    "offline_timeline",
    "presenter_view",
    "speaker_notes",
]
