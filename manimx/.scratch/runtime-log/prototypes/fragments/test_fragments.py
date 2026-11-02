"""Tests for the fragments prototype (run: pytest in this folder)."""

import numpy as np
import pytest
from runner import ClickScene, Input, ReactiveScene, SceneRunner, log_of, offline_click_events

from manimx.animation import Timeline
from manimx.userland import RIGHT, UP, Square
from manimx.userland.rate_functions import linear


def x(prepared, t, name="sq"):
    prepared.evaluate(t)
    return next(s for s in prepared_signals(prepared) if s.name == f"{name}.position.x").value


def plan_x(prepared, t, name="sq"):
    plan = prepared.plan
    plan.evaluate(t)
    return plan.value(next(s for s in plan.signals if s.name == f"{name}.position.x"))


def prepared_signals(prepared):
    return [track.signal for track in prepared.tracks]


class Slides(ReactiveScene):
    """Moves right, waits for a click, moves up; space shifts the square."""

    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)
        self.next_click(offline=1.0)
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.on("key:space", lambda value: self.play(self.square.animate.shift(RIGHT * 2), run_time=0.5, rate=linear))


# 1. handlers append fragments ---------------------------------------------------


def test_handler_appends_a_fragment_at_now():
    runner = SceneRunner(Slides())
    prepared = runner.prepared
    assert plan_x(prepared, 1.0) == pytest.approx(1.0)
    runner.input("key:space", 0.5)
    runner.advance_to(0.6)
    assert len(prepared.placements) == 4  # add, shift, shift up, fragment
    # Global 0.5 is compiled 0.5 in segment 0: at 1.0 both shifts are done.
    assert plan_x(prepared, 1.0) == pytest.approx(3.0)
    assert plan_x(prepared, 0.75) == pytest.approx(0.75 + 1.0)
    assert plan_x(prepared, 0.25) == pytest.approx(0.25)  # the past is unchanged


def test_fragment_during_a_hold_extends_the_segment_over_the_hold():
    runner = SceneRunner(Slides())
    prepared = runner.prepared
    runner.input("key:space", 3.0)  # holding at the click since global 1.0
    runner.input("click", 5.0)
    runner.advance_to(6.0)
    first, second = prepared.segments
    assert first.duration == pytest.approx(3.5)  # 1 s, 2 s of hold, 0.5 s of fragment
    assert second.offset >= first.end + 1.0  # the gap was opened
    # Live global time: before the fragment the hold shows x = 1.
    assert runner.timeline.state_at(2.9) is not None
    clip = runner.clip
    assert plan_x(prepared, clip.compiled_time(2.9)) == pytest.approx(1.0)
    assert plan_x(prepared, clip.compiled_time(3.25)) == pytest.approx(2.0)
    assert plan_x(prepared, clip.compiled_time(4.0)) == pytest.approx(3.0)
    # The second segment starts at the click (5.0), moves up from x = 3.
    assert clip.segment_starts[1] == pytest.approx(5.0)


# 2. next_click live and offline --------------------------------------------------


def test_next_click_offline_is_a_wait():
    prepared = Slides().prepare()
    assert len(prepared.segments) == 1 and prepared.duration == pytest.approx(3.0)


def test_next_click_offline_as_fired_events():
    prepared = ClickScene.__new__(ClickScene)
    scene = type("S", (ClickScene,), {"construct": Slides.construct})()
    prepared = scene.prepare()
    assert [s.waits_for for s in prepared.segments] == [None, "click:0"]
    timeline = Timeline(events=offline_click_events(prepared, 1.0))
    clip = timeline.add(prepared)
    timeline.resolve()
    assert clip.end == pytest.approx(3.0)  # same length as the wait path


def test_next_click_live_holds_until_click():
    runner = SceneRunner(Slides())
    assert runner.clip.end == float("inf") or runner.clip.end > 1e9
    runner.input("click", 4.0)
    runner.advance_to(4.0)
    assert runner.clip.end == pytest.approx(5.0)


# 3. per-tick handler ---------------------------------------------------------------


class Game(ReactiveScene):
    def construct(self):
        self.ball = Square(name="sq")
        self.add(self.ball)
        self.wait(0.1)
        self.velocity = 1.0

        def tick(index, inputs):
            for item in inputs:
                if item.name == "key:left":
                    self.velocity = -self.velocity
            self.ball.shift(RIGHT * self.velocity / 60)

        self.every_tick(tick)
        self.on("key:left", lambda value: None)


def test_ticks_run_on_a_fixed_grid_and_stamp_inputs():
    runner = SceneRunner(Game(), tick_rate=60)
    runner.input("key:left", 0.5001)  # stamped onto tick 31
    runner.advance_to(1.0)
    assert runner.tick == 61
    # 31 ticks right (0..30), 30 ticks left (31..60).
    assert plan_x(runner.prepared, 1.0) == pytest.approx(1 / 60)


# 4. determinism ----------------------------------------------------------------------


def test_replaying_recorded_inputs_rebuilds_the_identical_log():
    times = list(np.linspace(0.0, 3.0, 97))
    first = SceneRunner(Game(), tick_rate=60)
    for t, name in [(0.21, "key:left"), (0.7, "key:left"), (1.33, "key:left")]:
        first.input(name, t)
        first.advance_to(t + 0.05)
    first.advance_to(2.0)
    second = SceneRunner(Game(), tick_rate=60)
    second.replay(first.recorded, until=2.0)
    assert log_of(first.prepared, times) == log_of(second.prepared, times)

    slides_a = SceneRunner(Slides())
    for item in [Input("key:space", 0.3), Input("key:space", 2.0), Input("click", 2.2), Input("key:space", 2.4)]:
        slides_a.input(item.name, item.time)
        slides_a.advance_to(item.time)
    slides_b = SceneRunner(Slides())
    slides_b.replay(slides_a.recorded, until=2.4)
    assert log_of(slides_a.prepared, times) == log_of(slides_b.prepared, times)


# 5. fragments vs later static placements -------------------------------------------------


class Later(ReactiveScene):
    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.wait(1)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)  # static, 1..2
        self.play(self.square.animate.move_to(RIGHT * 5), run_time=1, rate=linear)  # static "to", 2..3
        self.on("go", lambda value: self.play(self.square.animate.move_to(UP * 3), run_time=0.5, rate=linear))


def test_rule_later_static_code_runs_from_where_the_fragment_left_it():
    runner = SceneRunner(Later())
    runner.input("go", 0.25)
    runner.advance_to(0.25)
    p = runner.prepared
    plan = p.plan
    y = next(s for s in plan.signals if s.name == "sq.position.y")
    plan.evaluate(1.0)
    assert plan.value(y) == pytest.approx(3.0)  # fragment's "to" holds ...
    assert plan_x(p, 1.5) == pytest.approx(0.5)  # ... the later static "by" still adds
    plan.evaluate(3.0)
    assert plan_x(p, 3.0) == pytest.approx(5.0)  # later static "to" wins after it
    plan.evaluate(3.0)
    assert plan.value(y) == pytest.approx(0.0)


# incremental plan == rebuilt plan -------------------------------------------------------


def test_incremental_plan_matches_rebuild():
    times = list(np.linspace(0.0, 3.0, 61))
    a = SceneRunner(Later(), incremental=True)
    b = SceneRunner(Later(), incremental=False)
    for r in (a, b):
        r.prepared.plan  # noqa: B018 (made before the fragments)
        r.input("go", 0.25)
        r.advance_to(0.25)
        r.input("go", 2.5)
        r.advance_to(2.5)
    assert a.plan_rebuilds == 0
    assert log_of(a.prepared, times)[2] == log_of(b.prepared, times)[2]


# 7. retiming the grown scene -------------------------------------------------------------


def test_clip_over_the_grown_scene_retimes():
    runner = SceneRunner(Slides())
    runner.input("key:space", 0.5)
    runner.input("click", 2.0)
    runner.advance_to(5.0)
    grown = runner.prepared
    expected = [plan_x(grown, t) for t in (0.0, 0.5, 0.75, 1.0)]
    # Offline replay of the performance: a non-live timeline with the click fired.
    runner.timeline.remove(runner.clip)
    timeline = Timeline(events={"click:0": 2.0})
    clip = timeline.add(grown)
    clip.set_speed(0.5)
    assert clip.end == pytest.approx(4.0)  # seg0 at half speed (2 s), click at 2.0, seg1 at half speed
    # Arbitrary order, pure: twice slower, same values.
    for t, value in reversed(list(zip((0.0, 1.0, 1.5, 2.0), expected, strict=True))):
        assert plan_x(grown, clip.compiled_time(t)) == pytest.approx(value)
    clip.set_scale(1, 3.0)
    timeline.resolve()
    assert clip.end == pytest.approx(2.0 + 3.0)
    assert timeline.state_at(1.2) is not None and timeline.state_at(6.5) is not None
