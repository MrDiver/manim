"""Handlers and fragments (ADR-0002): ``Scene.on`` runs at "now" on a
SceneRunner and appends what it plays to the growing PreparedScene.

Ported from the fragments prototype (.scratch/runtime-log/prototypes/fragments).
"""

import numpy as np
import pytest

from manimx.animation import Group, Scene
from manimx.playback import Timeline
from manimx.playback.runner import Input, SceneRunner, VirtualClock
from manimx.userland import RIGHT, UP, Square
from manimx.userland.rate_functions import linear


def value(prepared, t, name="sq.position.x"):
    plan = prepared.plan
    plan.evaluate(t)
    return plan.value(next(s for s in plan.signals if s.name == name))


def log_of(prepared, times):
    """Placements, segments and every signal's value at ``times``; comparable
    across runs (names, no uids)."""
    placements = [
        (type(p.animation).__name__, round(p.start, 9), round(p.duration, 9), p.order, tuple(e.track.signal.name for e in p.entries)) for p in sorted(prepared.placements, key=lambda p: p.order)
    ]
    segments = [(s.offset, s.duration, s.waits_for) for s in prepared.segments]
    plan = prepared.plan
    values = []
    for t in times:
        plan.evaluate(t)
        values.append(tuple(sorted((s.name, plain(plan.value(s))) for s in plan.signals)))
    return placements, segments, values


def plain(item):
    try:
        return repr(np.round(np.asarray(item, dtype=float), 9).tolist())  # repr: nan == nan
    except (TypeError, ValueError):
        return repr(item)


def run(scene, inputs, until):
    runner = SceneRunner(scene, VirtualClock())
    for t, name in inputs:
        runner.advance(to=t - 1e-6)  # the input is stamped to the tick at t
        runner.send(Input(name))
    runner.advance(to=until)
    return runner


class Slides(Scene):
    """Moves right, holds for "go", moves up; space shifts the square."""

    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)
        self.wait_for("go")
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.on("key:space", lambda value: self.play(self.square.animate.shift(RIGHT * 2), run_time=0.5, rate=linear))


def test_handler_appends_a_fragment_at_now():
    runner = run(Slides(), [(0.5, "key:space")], until=0.6)
    prepared = runner.prepared
    assert len(prepared.placements) == 4  # add, shift, shift up, fragment
    # Global 0.5 is compiled 0.5 in segment 0: at 1.0 both shifts are done.
    assert value(prepared, 1.0) == pytest.approx(3.0)
    assert value(prepared, 0.75) == pytest.approx(0.75 + 1.0)
    assert value(prepared, 0.25) == pytest.approx(0.25)  # the past is unchanged


def test_fragment_during_a_hold_extends_the_hold():
    runner = run(Slides(), [(3.0, "key:space"), (5.0, "go")], until=6.0)
    first, second = runner.prepared.segments
    assert first.duration == pytest.approx(3.5)  # 1 s, 2 s of hold, 0.5 s of fragment
    assert second.offset >= first.end + 1.0  # the gap to the next segment is kept
    prepared = runner.prepared
    assert value(prepared, 2.9) == pytest.approx(1.0)  # holding before the input
    assert value(prepared, 3.25) == pytest.approx(2.0)
    assert value(prepared, first.end) == pytest.approx(3.0)
    # The second segment starts at "go" and moves up from x = 3.
    assert value(prepared, second.end) == pytest.approx(3.0)
    assert value(prepared, second.end, "sq.position.y") == pytest.approx(1.0)
    runner.advance(to=5.5)
    assert runner.live_frame() is not None


def test_hold_releases_on_its_event_and_live_frame_follows():
    runner = run(Slides(), [(4.0, "go")], until=4.5)
    prepared = runner.prepared
    second = prepared.segments[1]
    # Live frame at 4.5 is half way through the second segment.
    expected = prepared.state_at(second.offset + 0.5)
    got = runner.live_frame()
    assert np.allclose(np.asarray(got.children[0].transform.matrix()), np.asarray(expected.children[0].transform.matrix()))


class Later(Scene):
    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.wait(1)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)  # static "by", 1..2
        self.play(self.square.animate.move_to(RIGHT * 5), run_time=1, rate=linear)  # static "to", 2..3
        self.on("go", lambda value: self.play(self.square.animate.move_to(UP * 3), run_time=0.5, rate=linear))


def test_later_static_code_runs_from_where_the_fragment_left_it():
    runner = run(Later(), [(0.25, "go")], until=0.3)
    prepared = runner.prepared
    assert value(prepared, 1.0, "sq.position.y") == pytest.approx(3.0)  # the fragment's "to" holds ...
    assert value(prepared, 1.5) == pytest.approx(0.5)  # ... the later static "by" still adds
    assert value(prepared, 3.0) == pytest.approx(5.0)  # the later static "to" wins after it
    assert value(prepared, 3.0, "sq.position.y") == pytest.approx(0.0)


def test_each_fragment_gets_its_own_orders():
    runner = run(Later(), [(0.25, "go"), (2.5, "go")], until=2.6)
    orders = [p.order for p in runner.prepared.placements]
    assert len(set(orders)) == len(orders)
    assert sorted(orders) == list(range(len(orders)))


class Grow(Scene):
    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.wait(2)
        self.on("make", lambda value: self.play(Square(name="new").animate.shift(UP), run_time=0.5, rate=linear))


def test_handler_can_add_new_nodes():
    runner = run(Grow(), [(0.5, "make")], until=1.0)
    assert value(runner.prepared, 2.0, "new.position.y") == pytest.approx(1.0)


def test_same_inputs_give_equal_prepared_scenes():
    times = list(np.linspace(0.0, 6.0, 97))
    inputs = [(0.3, "key:space"), (2.0, "key:space"), (2.2, "go"), (2.4, "key:space")]
    first = run(Slides(), inputs, until=4.0)
    second = SceneRunner(Slides(), VirtualClock())
    for tick, name, item in first.inputs:
        second.send(Input(name, item), tick=tick)
    second.advance(to=4.0)
    assert second.inputs == first.inputs
    assert log_of(first.prepared, times) == log_of(second.prepared, times)


def test_scrubbing_is_pure_and_retiming_works_after_fragments():
    runner = run(Slides(), [(0.5, "key:space"), (2.0, "go")], until=5.0)
    grown = runner.prepared
    times = [0.0, 0.5, 0.75, 1.0]
    expected = [value(grown, t) for t in times]
    assert [value(grown, t) for t in reversed(times)] == expected[::-1]  # any order, same values
    timeline = Timeline(events={"go": 2.0})
    clip = timeline.add(grown)
    clip.set_speed(0.5)
    for t, x in zip((0.0, 1.0, 1.5, 2.0), expected, strict=True):
        assert value(grown, clip.compiled_time(t)) == pytest.approx(x)
    clip.set_scale(1, 3.0)
    timeline.resolve()
    assert timeline.state_at(1.2) is not None and timeline.state_at(6.5) is not None


# -- appending to the plan (ticket 09) ----------------------------------------


class Mixed(Scene):
    """Static code before and after the inputs; handlers that move the
    square, rotate it and add new nodes."""

    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)
        self.wait(1)
        self.play(self.square.animate.move_to(RIGHT * 5), run_time=1)
        self.wait_for("go")
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.on("key:space", lambda value: self.play(self.square.animate.shift(RIGHT * 2), run_time=0.5, rate=linear))
        self.on("spin", lambda value: self.play(self.square.animate.rotate(1.0), run_time=0.5))
        self.on("make", lambda value: self.play(Square(name="new").animate.shift(UP), run_time=0.5, rate=linear))
        self.group = Group(Square(name="g0"))
        self.add(self.group)
        self.on("join", self.join)

    def join(self, value):
        self.group.add(Square(name="g1").shift(UP))
        self.play(self.group.animate.shift(RIGHT), run_time=0.5)


def test_appended_plan_gives_the_samples_of_a_full_rebuild():
    from manimx.animation.plan import ScenePlan

    runner = SceneRunner(Mixed(), VirtualClock())
    kept = runner.prepared.plan
    times = list(np.linspace(0.0, 9.0, 61))
    for t, name in [(0.3, "key:space"), (0.6, "make"), (1.5, "spin"), (2.0, "join"), (3.5, "key:space"), (4.0, "make"), (4.5, "go"), (5.0, "spin")]:
        runner.advance(to=t - 1e-6)
        runner.send(Input(name))
        runner.advance(to=t + 0.05)
        assert runner.prepared.plan is kept  # appended, not made again
        fresh = ScenePlan(runner.prepared)
        for sample in times + list(reversed(times)):
            kept.evaluate(sample)
            fresh.evaluate(sample)
            for signal in fresh.signals:
                assert plain(kept.value(signal)) == plain(fresh.value(signal)), (name, sample, signal.name)
            assert tree(kept.state_at(sample)) == tree(fresh.state_at(sample))


def tree(node):
    """A render object tree as comparable data: kinds, uids, transforms."""
    transform = getattr(node, "transform", None)
    return (
        type(node).__name__,
        node.uid,
        plain(transform.matrix()) if transform is not None else None,
        [tree(child) for child in getattr(node, "children", ())],
    )


# -- fragments that add nodes (ticket 10) --------------------------------------


def test_a_group_taking_in_a_node_keeps_the_scene_graph():
    runner = run(Mixed(), [(3.5, "go")], until=5.0)
    graph = runner.prepared.plan.graph
    names = {node.uid: node.name for root in runner.prepared.roots for node in root.family()}
    assert "g0" in [names.get(node.uid) for node in tree_nodes(runner.prepared.plan.state_at(5.0))]
    runner.send(Input("join"))
    runner.advance(to=5.6)
    assert runner.prepared.plan.graph is graph  # appended to, not made again
    names = {node.uid: node.name for root in runner.prepared.roots for node in root.family()}
    assert "g1" in [names.get(node.uid) for node in tree_nodes(runner.prepared.plan.state_at(5.6))]


def tree_nodes(node):
    yield node
    for child in getattr(node, "children", ()):
        yield from tree_nodes(child)


def test_replaying_the_inputs_gives_the_same_node_uids():
    """Node uids come from one counter per process, so two runs in one
    process differ by where the counter stood: the uids counted from each
    run's first node must be equal."""
    inputs = [(0.3, "make"), (1.0, "join"), (2.0, "make")]

    def uids():
        runner = run(Mixed(), inputs, until=3.0)
        nodes = [node for root in runner.prepared.roots for node in root.family()]
        first = min(node.uid for node in nodes)
        return [(type(node).__name__, node.uid - first) for node in nodes]

    assert uids() == uids()
