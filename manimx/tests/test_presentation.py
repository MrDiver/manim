"""PresentationRunner on a VirtualClock, and offline_timeline()."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from manimx.animation import Scene
from manimx.animation.presentation import Presentation, PresentationRunner, offline_timeline, presenter_view
from manimx.userland import RIGHT, UP, Circle, Square
from manimx.userland.rate_functions import linear


class Intro(Scene):
    """Say hello. Click to move the square up."""

    def construct(self) -> None:
        self.square = Square(name="sq")
        self.add(self.square)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)
        self.next_click(offline=1.0)
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.on("key:space", lambda v: self.play(self.square.animate.shift(RIGHT * v), run_time=0.5, rate=linear))


class Second(Scene):
    """The circle slide."""

    def construct(self) -> None:
        self.circle = Circle(name="ci")
        self.add(self.circle)
        self.play(self.circle.animate.shift(UP * 2), run_time=2, rate=linear)


class Talk(Presentation):
    def construct(self) -> list[Scene]:
        return [Intro(), Second()]


def _position(runner: PresentationRunner, name: str) -> list[float]:
    """Translation of the current slide's only root (``name`` documents which)."""
    matrix = np.asarray(runner.live_frame().children[0].transform.matrix(), dtype=float)
    return matrix[:3, 3].tolist()


def test_next_clicks_then_changes_slide() -> None:
    runner = PresentationRunner(Talk)
    runner.advance(to=2.0)
    runner.next()  # the click inside Intro
    assert runner.current == 0
    runner.advance(to=4.5)
    runner.next()  # no click left: Second
    assert runner.current == 1
    runner.next()  # past the last slide: nothing
    assert runner.current == 1
    assert [(e.kind, e.slide) for e in runner.events] == [
        ("slide", 0), ("click", 0), ("next", 0), ("slide", 1), ("next", 1),
    ]  # fmt: skip


def test_the_next_slide_is_entered_on_the_runner_that_showed_it_as_next() -> None:
    runner = PresentationRunner(Talk)
    shown_as_next = runner.runner(1)
    runner.advance(1.5)
    runner.next()  # the click
    runner.next()  # the next slide
    assert runner.runner() is shown_as_next
    runner.advance(2.5)
    np.testing.assert_allclose(_position(runner, "ci"), [0.0, 1.0, 0.0], atol=1e-9)


def test_back_returns_to_the_previous_slide_as_it_was_left() -> None:
    runner = PresentationRunner(Talk)
    runner.advance(to=1.0)
    runner.next()
    runner.advance(to=1.5)
    runner.next()  # Intro left halfway through its second animation
    runner.advance(to=2.5)  # Second shown 1 s: circle at y=1
    assert _position(runner, "ci")[1] == pytest.approx(1.0)
    runner.back()  # Second has no step to undo
    assert runner.current == 0
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 0.5], abs=0.02)  # where it was left (a click lands a tick late)
    assert runner.now == pytest.approx(2.5)
    with pytest.raises(ValueError):
        runner.advance(to=2.0)  # time only moves forward
    runner.advance(to=3.5)
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 1.0])  # it plays on
    runner.next()  # every click is used: forward to Second, from its beginning
    runner.advance(to=4.0)
    assert _position(runner, "ci")[1] == pytest.approx(0.5)
    assert [(v.slide, v.start, v.end) for v in runner.visits] == [(0, 0.0, 1.5), (1, 1.5, 2.5), (0, 2.5, 3.5), (1, 3.5, None)]
    assert [v.local_start for v in runner.visits] == pytest.approx([0.0, 0.0, 1.5, 0.0])


def test_back_undoes_the_last_click() -> None:
    runner = PresentationRunner(Talk)
    runner.advance(to=1.5)
    runner.next()  # the click: the square moves up
    runner.advance(to=3.0)
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 1.0], abs=0.02)
    runner.back()
    assert runner.current == 0
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 0.0], abs=1e-6)  # waiting for the click again
    runner.advance(to=5.0)
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 0.0], abs=1e-6)
    runner.next()  # the same click again
    runner.advance(to=6.0)
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 1.0], abs=0.02)
    runner.back()
    runner.back()  # nothing left to undo on the first slide
    assert runner.current == 0
    assert [e.kind for e in runner.events].count("back") == 3


def test_back_undoes_a_widget_press() -> None:
    class Counter(Scene):
        def construct(self) -> None:
            from manimx.userland import Button

            self.count = 0
            self.add(Button(name="add"))
            self.on("widget:add", self.press)

        def press(self, value: Any) -> None:
            self.count += 1

    class Deck(Presentation):
        def construct(self) -> list[Scene]:
            return [Counter()]

    runner = PresentationRunner(Deck)
    runner.advance(to=0.5)
    runner.input("widget:add", 1)
    runner.advance(to=1.0)
    runner.input("widget:add", 2)
    runner.advance(to=1.5)
    assert runner.runner().scene.count == 2
    runner.back()
    assert runner.runner().scene.count == 1


def test_other_inputs_go_to_the_current_slide() -> None:
    runner = PresentationRunner(Talk)
    runner.advance(to=0.5)
    runner.input("key:space", 2)
    runner.advance(to=1.5)
    assert _position(runner, "sq")[0] == pytest.approx(3.0)


def test_presenter_view() -> None:
    runner = PresentationRunner(Talk)
    runner.advance(to=1.0)
    assert presenter_view(runner) == {
        "current": "Intro", "next": "Second", "notes": "Say hello. Click to move the square up.",
        "elapsed": 1.0, "on_slide": 1.0, "slide": 1, "slides": 2,
    }  # fmt: skip


def test_a_slide_works_on_its_own() -> None:
    assert Second().prepare().duration == pytest.approx(2.0)


def test_offline_timeline_scopes_clicks_per_slide() -> None:
    timeline = offline_timeline(Talk)
    timeline.resolve()  # strict: nothing waits
    assert timeline.duration == pytest.approx(3.0 + 2.0)
    events = [s.waits_for for clip in timeline.clips for s in clip.scene.segments if s.waits_for]
    assert events == ["Intro:click:0"]


def test_two_clips_of_one_slide_have_their_own_clicks() -> None:
    class Twice(Presentation):
        def construct(self) -> list[Scene]:
            return [Intro(), Intro()]

    timeline = offline_timeline(Twice)
    first, second = ([s.waits_for for s in clip.scene.segments if s.waits_for] for clip in timeline.clips)
    assert first != second
    timeline.fire(first[0], 10.0)
    timeline.resolve()
    assert [t.start for t in timeline.clips[1].timings] == pytest.approx([3.0, 5.0])


def test_reload_rebuilds_the_current_slide_from_new_code_at_the_same_step() -> None:
    class Moved(Scene):
        """Changed notes."""

        def construct(self) -> None:
            self.square = Square(name="sq")
            self.add(self.square)
            self.play(self.square.animate.shift(RIGHT * 2), run_time=1, rate=linear)  # was RIGHT
            self.next_click(offline=1.0)
            self.play(self.square.animate.shift(UP), run_time=1, rate=linear)

    class Edited(Presentation):
        def construct(self) -> list[Scene]:
            return [Moved(), Second()]

    runner = PresentationRunner(Talk)
    runner.advance(to=1.5)
    runner.next()
    runner.advance(to=3.0)
    assert _position(runner, "sq")[:2] == pytest.approx([1.0, 1.0], abs=0.02)
    runner.reload(Edited)
    assert runner.current == 0 and runner.notes[0] == "Changed notes."
    assert _position(runner, "sq")[:2] == pytest.approx([2.0, 1.0], abs=0.02)  # the click is still made
    assert runner.now == pytest.approx(3.0) and runner.visits[-1].local_start == pytest.approx(3.0)
    runner.next()  # no click left: on to the next slide as before
    assert runner.current == 1
