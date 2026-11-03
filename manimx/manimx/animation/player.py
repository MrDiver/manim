"""Player and Excursion (spec "Player", design §3.5).

A :class:`Player` plays a :class:`Performance` like a video: its
``timeline()`` with the raw audio. Pausing at ``t`` starts an
:class:`Excursion`: a fresh :class:`SceneRunner` for the slide shown at
``t``, rebuilt by sending that visit's recorded inputs again up to the
visit's clock at ``t`` (:func:`.performance.replay_visit`). The viewer then uses the slide's widgets and keys
on the fork. Playing drops the fork; what shows is the Performance again.

Decisions:

* **The fork replays, the playback does not.** Playing reads the
  Performance's Timeline (the recorded Logs). Only a pause builds a new
  runner, so the Logs that playback reads are never touched and frames
  after resuming are the recording's frames.
* **An Excursion never writes back.** Its inputs go to the fork's own
  input list; the Performance's ``visit_inputs`` and ``events`` stay as
  recorded, and nothing of an Excursion is saved.
* **The Excursion has its own clock**, starting at the slide's clock at
  the pause; it runs while the viewer explores (animations a handler
  starts play out), while the Player's time stays where it paused.
* The slides come from the Presentation class named in the Performance
  (``module:qualname``), or the one given.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .performance import replay_visit
from .runner import Input, SceneRunner

if TYPE_CHECKING:
    from ..renderer.config import ViewState
    from .performance import Performance
    from .presentation import Presentation, Visit
    from .timing import Timeline


def presentation_class(performance: Performance) -> type[Presentation]:
    """The Presentation class named in ``performance`` (``module:qualname``)."""
    module, _, name = performance.presentation.partition(":")
    found: Any = importlib.import_module(module)
    for part in name.split("."):
        found = getattr(found, part)
    return found


class Excursion:
    """A fork of slide ``slide`` at the slide's clock ``local``: inputs go
    here, never into the Performance."""

    def __init__(self, slide: int, runner: SceneRunner, local: float) -> None:
        self.slide = slide
        self.runner = runner
        self.local = local
        """The fork's clock now."""

    def input(self, name: str, value: Any = None) -> None:
        """Send an input (a key, ``widget:<name>`` with its value) at now."""
        self.runner.send(Input(name, value))
        self.runner.advance(self.local)

    def advance(self, seconds: float) -> None:
        """Let the fork's clock run on by ``seconds``."""
        self.local += seconds
        self.runner.advance(self.local)

    def view(self) -> tuple[ViewState, ...]:
        """The forked slide at now, through its camera(s)."""
        view = self.runner.live_view()
        return tuple(view) if isinstance(view, Sequence) else (view,)


class Player:
    """Plays ``performance``; :meth:`pause` may start an :class:`Excursion`."""

    def __init__(self, performance: Performance, presentation: type[Presentation] | None = None) -> None:
        self.performance = performance
        self.presentation = presentation or presentation_class(performance)
        self.timeline: Timeline = performance.timeline(self.presentation)
        self.time = 0.0
        """Presentation time shown."""
        self.excursion: Excursion | None = None

    @property
    def duration(self) -> float:
        return self.timeline.duration

    def visit_at(self, t: float) -> Visit:
        """The visit shown at ``t`` (the last one from its end on)."""
        return self.performance.visits[self.visit_number_at(t)]

    def visit_number_at(self, t: float) -> int:
        """The number of the visit shown at ``t`` (see :meth:`visit_at`)."""
        visits = self.performance.visits
        return next((n for n in reversed(range(len(visits))) if visits[n].start <= t + 1e-12), 0)

    def frame(self) -> tuple[ViewState, ...]:
        """What shows now: the Excursion's slide, else the recording at :attr:`time`."""
        if self.excursion is not None:
            return self.excursion.view()
        return self.timeline.frame_at(self.time)

    def play_to(self, t: float) -> None:
        """Show the recording at ``t`` (playing or scrubbing); drops any Excursion."""
        self.excursion = None
        self.time = min(max(0.0, t), self.duration)

    def pause(self, t: float | None = None) -> Excursion:
        """Fork the slide shown at ``t`` (default: now) by replaying its inputs up to then."""
        if t is not None:
            self.play_to(t)
        number = self.visit_number_at(self.time)
        visit = self.performance.visits[number]
        local = visit.local_start + (self.time - visit.start)
        runner = replay_visit(self.presentation, self.performance, number, until=local)
        self.excursion = Excursion(visit.slide, runner, local)
        return self.excursion

    def resume(self) -> float:
        """Drop the Excursion: the recording at the paused time shows again."""
        self.excursion = None
        return self.time


__all__ = ["Excursion", "Player", "presentation_class"]
