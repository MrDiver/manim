"""Presentation and PresentationRunner (spec "Presentation", design §3.5).

A :class:`Presentation` is a scene whose ``construct()`` returns its
slides: ordinary scene instances, each of which also works on its own.

A :class:`PresentationRunner` drives a presentation on one clock (a
:class:`VirtualClock` unless given another). Every visit of a slide
gets a fresh slide instance and its own :class:`SceneRunner`, on a local
clock that starts at 0 when the slide is entered.

- ``next()`` releases the slide's next ``next_click`` hold; when every
  hold has been released it goes to the next slide.
- ``back()`` undoes the slide's last **step** (a click, a widget input,
  the start of a game): the slide is shown as it was just before it,
  with no animation played again. A slide with no step left goes to the
  previous slide, shown as it was left. Back inside a game starts the
  game again; a second back goes to the step before the game.
- Entering a slide forward starts it from its beginning: its animations
  play, its clicks wait, a game starts over.
- ``input()`` sends any other input to the current slide.

Decisions:

* **Back is undo, as in a slideshow program**: the audience asked to
  see the last step again, not the whole slide. Keys inside a game are
  not steps (undoing 200 key presses one by one helps nobody).
* **Every back starts a new visit** rebuilt from the kept inputs (the
  inputs before the undone step, or all of the previous visit's), on a
  VirtualClock, entered at that clock's time (``Visit.local_start``). A
  runner only moves forward, and the rebuilt run is exact because the
  inputs are stamped to ticks. The recording stays append-only: the
  talk as given, back-steps included.
* **A visit is a run of the slide from its beginning** (rebuilt up to
  where it is entered), not a stretch of one run per slide. So the
  Performance keeps each visit's inputs (see :mod:`.performance`).
* ``next()`` counts the ``NEXT`` inputs it has sent to the visit instead
  of asking which holds were released, because an input only runs on
  the slide runner's next tick; the count decides click or slide change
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
from ..animation.scene import Scene
from .timing import Timeline

if TYPE_CHECKING:
    from ..robjects import Frame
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
        games = {part.end_event for part in runner.live_parts}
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
    local_start: float = 0.0
    """The slide's clock when it was entered (0: a visit starts the
    slide; only a recording of format 1 has others)."""
    end: float | None = None
    local_end: float | None = None


@dataclass(frozen=True)
class PerformanceEvent:
    """Something that happened, on the presentation clock."""

    time: float
    kind: str
    """"slide" (entered), "click", "next" (left forward or past the end), "back", "input",
    "reload" (the deck's code changed)."""
    slide: int
    name: str = ""
    value: Any = None


class PresentationRunner:
    """Runs a presentation's slides on one clock and routes the inputs."""

    def __init__(self, presentation: type[Presentation], clock: Clock | None = None) -> None:
        self.presentation = presentation
        self.clock = clock if clock is not None else VirtualClock()
        self.slides = presentation().slides()
        """The slide instances; a slide's entry is replaced by a fresh one
        each time it is entered."""
        self.names = [type(slide).__name__ for slide in self.slides]
        self.notes = [speaker_notes(slide) for slide in self.slides]
        self.visit_runners: list[SceneRunner] = []
        """Per visit, the runner that ran it (parallel to :attr:`visits`)."""
        self.local = 0.0
        """How far the current visit's clock has run."""
        self._nexts_sent = 0
        self._previews: dict[int, SceneRunner] = {}
        self.now = 0.0
        """Presentation time."""
        self.current = 0
        self.visits: list[Visit] = []
        self.events: list[PerformanceEvent] = []
        self._enter(0)

    def runner(self, k: int | None = None) -> SceneRunner:
        """The current visit's runner; for another slide ``k``, a runner of
        it as it is entered (at its clock's 0), as the next-slide picture."""
        if k is None or k == self.current:
            return self.visit_runners[-1]
        if k not in self._previews:
            self._previews[k] = SceneRunner(self.presentation().slides()[k], VirtualClock())
        return self._previews[k]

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
        self.local += t - self.now
        self.now = t
        self.runner().advance(self.local)

    def next(self) -> None:
        """The slide's next click, or the next slide when no click is left."""
        k = self.current
        holds = sum(1 for segment in self.runner().prepared.segments if segment.offline is not None)
        if self._nexts_sent < holds:
            self._nexts_sent += 1
            self._record("click", NEXT)
            self._send(Input(NEXT))
        else:
            self._record("next")
            if k + 1 < len(self.slides):
                self._leave()
                self._enter(k + 1)

    def back(self) -> None:
        """Undo the slide's last step; at a slide with none, show the
        previous slide as it was left (see the module docs)."""
        self._record("back")
        runner = self.runner()
        entered = round(self.visits[-1].local_start / runner.dt)
        steps = [tick for tick in steps_of(runner, entered) if tick > 0]
        if steps:
            self._leave()
            self._enter(self.current, runner.inputs, before=steps[-1])
        elif self.current > 0:
            k = self.current - 1
            number = max(n for n, visit in enumerate(self.visits) if visit.slide == k)
            left = self.visits[number].local_end
            self._leave()
            self._enter(k, self.visit_runners[number].inputs, at=left)

    def reload(self, presentation: type[Presentation]) -> None:
        """Run ``presentation`` (the deck's code after an edit) from now on:
        the current slide is rebuilt from the new code with the visit's
        inputs, at its clock's time, so it shows the same step. Raises
        what the new code raises, and then changes nothing."""
        slides = presentation().slides()
        k = min(self.current, len(slides) - 1)
        rebuilt = _rebuild(slides[k], self.runner().inputs, None, self.local)  # raises before anything changed
        self.presentation, self.slides = presentation, slides
        self.names = [type(slide).__name__ for slide in slides]
        self.notes = [speaker_notes(slide) for slide in slides]
        self._previews.clear()
        self._record("reload")
        self._leave()
        self._start_visit(k, *rebuilt)

    def input(self, name: str, value: Any = None) -> None:
        """Any other input (a key, a widget value) for the current slide."""
        self._record("input", name, value)
        self._send(Input(name, value))

    # -- inside ---------------------------------------------------------------------

    def _send(self, item: Input) -> None:
        runner = self.runner()
        runner.send(item)
        runner.advance(self.local)

    def _record(self, kind: str, name: str = "", value: Any = None) -> None:
        self.events.append(PerformanceEvent(self.now, kind, self.current, name, value))

    def _leave(self) -> None:
        visit = self.visits[-1]
        visit.end, visit.local_end = self.now, self.local

    def _enter(self, k: int, inputs: list[tuple[int, str, Any]] = (), before: int | None = None, at: float | None = None) -> None:  # type: ignore[assignment]
        """Start slide ``k`` on a fresh instance: from its beginning, or
        rebuilt from ``inputs`` (those before tick ``before``) at its
        clock's ``at`` (default: just before that tick)."""
        preview = self._previews.pop(k, None)
        if preview is not None and not inputs and at is None:
            # The next-slide picture's runner is this slide as it is
            # entered: the visit runs on it, with no second construct().
            preview.advance(0.0)
            self._start_visit(k, preview, 0.0)
            return
        self._start_visit(k, *_rebuild(self.presentation().slides()[k], inputs, before, at))

    def _start_visit(self, k: int, runner: SceneRunner, local: float) -> None:
        self.current = k
        self.slides[k] = runner.scene
        self.visit_runners.append(runner)
        self.local = local
        self._nexts_sent = sum(1 for _, name, _ in runner.inputs if name == NEXT)
        self.visits.append(Visit(k, self.now, local_start=local))
        self._record("slide")


def _rebuild(slide: Scene, inputs: list[tuple[int, str, Any]], before: int | None, at: float | None) -> tuple[SceneRunner, float]:
    """A run of ``slide`` with ``inputs`` (those before tick ``before``)
    sent again, at its clock's ``at`` (default: just before that tick)."""
    runner = SceneRunner(slide, VirtualClock())
    for tick, name, value in inputs:
        if before is None or tick < before:
            runner.send(Input(name, value), tick=tick)
    local = (before - 1) * runner.dt if before is not None else (at or 0.0)
    runner.advance(local)
    return runner, local


def steps_of(runner: SceneRunner, entered: int = 0) -> list[int]:
    """The ticks of a visit's steps, in order: each click, each widget
    input and each start of a live part (the keys inside a game are not
    steps; undoing the game's start plays it again). A live part that
    started as the visit was entered (tick ``entered``) is not a step, so
    a second back after restarting a game goes on to the step before."""
    ticks = {tick for tick, name, _ in runner.inputs if name == NEXT or name.startswith("widget:")}
    return sorted(ticks | {tick for tick in runner.started if tick > entered + 1})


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
