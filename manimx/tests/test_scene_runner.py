"""SceneRunner on a VirtualClock (ADR-0002, spec "SceneRunner").

The phase-0 gate: a runner that gets no inputs gives the same scene as
``Scene.prepare()`` for every example and project scene.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from pathlib import Path

import numpy as np
import pytest

import manimx.examples as examples
from manimx.animation import Scene
from manimx.playback import SceneRunner, VirtualClock
from manimx.playback.runner import Input
from manimx.userland import Circle

PROJECTS = Path(__file__).parent / "projects"


def _project_package(project: Path) -> str:
    """Import ``project/scenes`` as its own package (every project calls
    its package ``scenes``)."""
    name = f"_runner_gate_{project.name.replace('-', '_')}"
    if name not in sys.modules:
        init = project / "scenes" / "__init__.py"
        spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(init.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return name


def scene_classes() -> list:
    modules = [(f"manimx.examples.{m.name}", ()) for m in pkgutil.iter_modules(examples.__path__)]
    for project in sorted(p for p in PROJECTS.iterdir() if (p / "scenes").is_dir()):
        package = _project_package(project)
        modules += [(f"{package}.{p.stem}", ()) for p in sorted((project / "scenes").glob("*.py")) if p.stem != "__init__"]
    found = []
    for name, marks in modules:
        module = importlib.import_module(name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, Scene) and cls.__module__ == module.__name__ and "construct" in cls.__dict__:
                found.append(pytest.param(cls, id=f"{name}.{cls.__name__}", marks=marks))
    return found


def values(prepared, times) -> list:
    """Every signal's value at ``times``, listed per node in the scene's
    node order, then the camera's (``plan.signals`` is not in a repeatable
    order). ``parent`` signals hold uids, which differ between two
    instances: they are compared as positions in the node order."""
    plan = prepared.plan
    nodes = list(dict.fromkeys(n for r in prepared.roots for n in r.family()))
    ordinal = {node.uid: i for i, node in enumerate(nodes)}
    known = {s.id for s in plan.signals}
    ordered = [s for node in [*nodes, prepared.camera] for s in node.signals() if s.id in known]
    rows = []
    for t in times:
        plan.evaluate(t)
        row = []
        for s in ordered:
            if s.name.endswith(".parent"):
                row.append(ordinal.get(int(plan.value(s)), -1))
                continue
            try:
                row.append(repr(np.round(np.asarray(plan.value(s), dtype=float), 9).tolist()))  # repr: nan == nan
            except (TypeError, ValueError):
                row.append(repr(type(plan.value(s))))
        rows.append(row)
    return rows


@pytest.mark.parametrize("cls", scene_classes())
def test_runner_without_inputs_equals_prepare(cls) -> None:
    expected = cls().prepare()
    runner = SceneRunner(cls(), VirtualClock())
    runner.advance(to=expected.duration)
    got = runner.prepared
    assert [(s.offset, s.duration, s.waits_for) for s in got.segments] == [(s.offset, s.duration, s.waits_for) for s in expected.segments]
    # A live part runs on the runner even without inputs; prepare() only holds.
    end = min([part.begin for part in runner._compiler.live_parts], default=expected.duration)
    times = list(np.linspace(0.0, end, 50))
    assert values(got, times) == values(expected, times)


class _Grow(Scene):
    def construct(self) -> None:
        circle = Circle()
        self.add(circle)
        self.play(circle.animate.shift([2.0, 0.0, 0.0]), run_time=1.0)


def test_send_stamps_inputs_to_the_next_tick() -> None:
    clock = VirtualClock()
    runner = SceneRunner(_Grow(), clock)
    runner.send(Input("click"))
    runner.advance(to=0.5)
    runner.send(Input("key:space", value=True))
    runner.advance(to=0.51)
    # 60 Hz: ticks 0..30 ran by 0.5 s, so the second input waits for tick
    # 31, at 31/60 = 0.5167 s.
    assert runner.inputs == [(0, "click", None)]
    runner.advance(to=0.52)
    assert runner.inputs == [(0, "click", None), (31, "key:space", True)]
    assert clock.now() == pytest.approx(0.52)


def test_send_to_a_tick_that_ran_is_an_error() -> None:
    runner = SceneRunner(_Grow(), VirtualClock())
    runner.advance(to=0.5)
    with pytest.raises(ValueError, match="already run"):
        runner.send(Input("click"), tick=3)


class _Hold(Scene):
    def construct(self) -> None:
        circle = Circle()
        self.add(circle)
        self.play(circle.animate.shift([2.0, 0.0, 0.0]), run_time=1.0)
        self.wait_for("go")
        self.play(circle.animate.shift([2.0, 0.0, 0.0]), run_time=1.0)


def _transform(frame) -> list:
    return np.asarray(frame.children[0].transform.matrix(), dtype=float).round(9).tolist()


def test_live_frame_is_the_prepared_frame_at_now() -> None:
    runner = SceneRunner(_Hold(), VirtualClock())
    runner.advance(to=0.5)
    assert _transform(runner.live_frame()) == _transform(runner.prepared.state_at(0.5))
    assert _transform(runner.live_frame()) != _transform(runner.prepared.state_at(0.0))


def test_live_frame_holds_at_an_unfired_event() -> None:
    runner = SceneRunner(_Hold(), VirtualClock())
    runner.advance(to=5.0)
    assert _transform(runner.live_frame()) == _transform(runner.prepared.state_at(1.0))


def test_prepare_is_the_runner_result() -> None:
    scene = _Grow()
    prepared = scene.prepare()
    assert prepared is scene.prepare()
    assert prepared.duration == pytest.approx(1.0)


class _Click(Scene):
    def construct(self) -> None:
        circle = Circle()
        self.add(circle)
        self.play(circle.animate.shift([2.0, 0.0, 0.0]), run_time=1.0)
        self.next_click(offline=0.5)
        self.play(circle.animate.shift([2.0, 0.0, 0.0]), run_time=1.0)


def test_next_click_holds_until_a_next_input() -> None:
    runner = SceneRunner(_Click(), VirtualClock())
    runner.advance(to=3.0)
    assert _transform(runner.live_frame()) == _transform(runner.prepared.state_at(1.0))
    runner.send(Input("next"))  # stamped to tick 181 = 3.0167 s
    runner.advance(to=181 / 60 + 0.5)
    second = runner.prepared.segments[1].offset
    assert _transform(runner.live_frame()) == _transform(runner.prepared.state_at(second + 0.5))


class _Pause(Scene):
    offline = 0.5

    def construct(self) -> None:
        self.add(Circle())
        self.wait(1.0)
        self.next_click(offline=self.offline)
        self.wait(1.0)


def _offline_clip(offline: float):
    from manimx.playback.timing import Timeline

    scene = _Pause()
    scene.offline = offline
    timeline = Timeline()
    clip = timeline.add(scene.prepare())
    timeline.resolve()
    return timeline, clip


def test_offline_click_is_a_wait() -> None:
    timeline, clip = _offline_clip(0.5)
    assert [t.start for t in clip.timings] == pytest.approx([0.0, 1.5])
    assert timeline.duration == pytest.approx(2.5)


def test_offline_click_of_zero_is_skipped() -> None:
    timeline, _ = _offline_clip(0.0)
    assert timeline.duration == pytest.approx(2.0)


def test_a_click_retimes_like_any_hold() -> None:
    timeline, clip = _offline_clip(0.5)
    timeline.fire(clip.scene.segments[1].waits_for, 4.0)
    assert [start for _, _, start, _ in timeline.segments()] == pytest.approx([0.0, 4.0])
    assert timeline.duration == pytest.approx(5.0)
