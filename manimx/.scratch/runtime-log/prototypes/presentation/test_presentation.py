"""Tests for the presentation prototype (pytest in this folder)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from presentation import (
    Player,
    Presentation,
    PresentationRunner,
    offline_timeline,
    presenter_view,
)
from runner import ReactiveScene, _plain

from manimx.animation.audio import Sound
from manimx.userland import RIGHT, UP, Circle, Square
from manimx.userland.rate_functions import linear

HERE = Path(__file__).parent


class Intro(ReactiveScene):
    """Say hello. Click to move the square up."""

    def construct(self):
        self.square = Square(name="sq")
        self.add(self.square)
        self.play(self.square.animate.shift(RIGHT), run_time=1, rate=linear)
        self.next_click(offline=1.0)
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.on("key:space", lambda v: self.play(self.square.animate.shift(RIGHT * v), run_time=0.5, rate=linear))


class Second(ReactiveScene):
    """The circle slide."""

    def construct(self):
        self.circle = Circle(name="ci")
        self.add(self.circle)
        self.play(self.circle.animate.shift(UP * 2), run_time=2, rate=linear)


class Talk(Presentation):
    def construct(self):
        return [Intro(), Second()]


def sine(seconds, rate=48_000):
    t = np.arange(round(seconds * rate)) / rate
    return Sound((0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), rate)


def perform():
    """Intro: space at 0.5 (value 2), click at 2.0, next at 4.5; Second until
    5.5, back at 5.5, Intro shown 1 s, next at 6.5 back to Second, end 9."""
    runner = PresentationRunner(Talk)
    runner.input("key:space", 0.5, 2)
    runner.next(2.0)
    runner.next(4.5)
    runner.back(5.5)
    runner.next(6.5)
    return runner, runner.finish(9.0, sine(9.0))


def values(prepared, compiled):
    plan = prepared.plan
    plan.evaluate(compiled)
    return {s.name: _plain(plan.value(s)) for s in plan.signals if "." in s.name}


def x(prepared, compiled, name):
    return float(eval(values(prepared, compiled)[f"{name}.position.x" if name == "sq" else f"{name}.position.y"]))


def perf_value(timeline, t, name):
    for clip in timeline.clips:
        c = clip.compiled_time(t)
        if c is not None and (clip.end == t or clip.timings[0].start <= t < clip.end):
            return x(clip.scene, c, name)
    return None


# 1. the runner and the Performance ----------------------------------------------------


def test_performance_records_events_and_visits():
    _, performance = perform()
    kinds = [(e.kind, e.slide, round(e.time, 6)) for e in performance.events]
    assert kinds == [
        ("slide", 0, 0.0), ("input", 0, 0.5), ("click", 0, 2.0), ("next", 0, 4.5), ("slide", 1, 4.5),
        ("back", 1, 5.5), ("slide", 0, 5.5), ("next", 0, 6.5), ("slide", 1, 6.5),
    ]  # fmt: skip
    assert [(v.slide, v.start, v.end) for v in performance.visits] == [(0, 0, 4.5), (1, 4.5, 5.5), (0, 5.5, 6.5), (1, 6.5, 9.0)]
    assert performance.audio.duration == pytest.approx(9.0)
    assert performance.notes[0].startswith("Say hello")


# 2. back and forward again -----------------------------------------------------------


def test_back_shows_last_state_forward_continues():
    runner, performance = perform()
    # Second was left at local 1.0 (circle y=1); forward again continues from 1.0.
    assert performance.visits[3].local_start == pytest.approx(1.0)
    assert performance.local_ends[1] == pytest.approx(3.5)
    timeline = performance.timeline()
    assert perf_value(timeline, 6.0, "sq") == pytest.approx(3.0)  # Intro at its end: 1 + 2 (space)
    assert perf_value(timeline, 5.4, "ci") == pytest.approx(0.9 * 2 / 2)
    assert perf_value(timeline, 6.6, "ci") == pytest.approx(1.1)  # continues from 1.0
    assert perf_value(timeline, 8.9, "ci") == pytest.approx(2.0)  # done, holds


# 3. Performance -> FrameSource: render, export ------------------------------------------


def test_timeline_matches_the_live_logs():
    runner, performance = perform()
    timeline = performance.timeline()
    for t in np.arange(0.0, 9.0, 0.1):
        visit = performance.visit_at(t)
        live = runner.runners[visit.slide]
        local = visit.local_start + (t - visit.start)
        c = live.clip.compiled_time(local)
        expected = values(live.prepared, live.prepared.duration if c is None else c)  # past its end: holds
        clip = timeline.clips[performance.visits.index(visit)]
        assert values(clip.scene, clip.compiled_time(t)) == expected, t
    assert timeline.duration == pytest.approx(9.0)


def test_stems_and_export_session():
    from manimx.drivers.session import export_session

    _, performance = perform()
    timeline = performance.timeline()
    stems = timeline.stems(0.0, 9.0)
    assert any(np.any(s) for s in stems.values())
    session = export_session(timeline, HERE / "out" / "performance.mp4", fps=15)
    otio = json.loads(session.otio.read_text())
    assert session.stems and otio


@pytest.mark.skipif(not os.environ.get("VK_ICD_FILENAMES"), reason="GPU render: set VK_ICD_FILENAMES")
def test_render_performance_video():
    from manimx.drivers import RenderSettings, VideoFile, load_source, render
    from manimx.renderer.config import RenderConfig

    _, performance = perform()
    timeline = performance.timeline()
    source = load_source(timeline)
    assert source.duration == pytest.approx(9.0) and source.audio is not None
    out = HERE / "out" / "performance.mp4"
    stats = render(timeline, VideoFile(out), RenderSettings(config=RenderConfig(pixel_width=320, pixel_height=180), fps=15))
    assert stats.frames == 136 and out.stat().st_size > 1000


# 4. NLE both ways ---------------------------------------------------------------------


def test_performance_timeline_is_editable():
    _, performance = perform()
    timeline = performance.timeline()
    timeline.resolve()
    first = timeline.clips[0]
    first.set_scale(0, 2.0)  # the first second of Intro plays twice as slow
    timeline.resolve()
    assert first.compiled_time(1.0) == pytest.approx(0.5)
    last = timeline.clips[-1]
    last.move(7.0)
    timeline.resolve()
    assert last.compiled_time(7.0) is not None
    timeline.state_at(7.5)


def test_offline_presentation_is_a_normal_timeline():
    timeline = offline_timeline(Talk)
    timeline.resolve()  # strict: nothing waits
    assert timeline.duration == pytest.approx(3.0 + 2.0)
    timeline.clips[1].set_speed(2.0)
    assert timeline.duration == pytest.approx(4.0)


# 5. Player + Excursion ------------------------------------------------------------------


def test_excursion_forks_and_resume_restores():
    _, performance = perform()
    player = Player(performance)
    t = 1.5  # Intro, holding at the click, after the space fragment
    before = [values(c.scene, c.compiled_time(t)) for c in player.timeline.clips if c.compiled_time(t) is not None]
    excursion = player.pause(t)
    fork = excursion.runner
    assert values(fork.prepared, fork.clip.compiled_time(excursion.local)) == before[0]  # determinism
    excursion.input("key:space", 0.1, 5)
    excursion.input("click", 0.0)
    fork.advance_to(excursion.local + 2)
    assert x(fork.prepared, fork.clip.compiled_time(excursion.local + 0.6), "sq") == pytest.approx(8.0)
    resumed = player.resume()
    after = [values(c.scene, c.compiled_time(resumed)) for c in player.timeline.clips if c.compiled_time(resumed) is not None]
    assert after == before
    for t2 in (2.5, 5.7, 8.0):
        clip = player.timeline.clips[performance.visits.index(performance.visit_at(t2))]
        assert values(clip.scene, clip.compiled_time(t2)) is not None


# 6. presenter view -------------------------------------------------------------------


def test_presenter_view():
    runner = PresentationRunner(Talk)
    runner.advance_to(1.0)
    view = presenter_view(runner)
    assert view == {"current": "Intro", "next": "Second", "notes": "Say hello. Click to move the square up.",
                    "elapsed": 1.0, "on_slide": 1.0, "slide": 1, "slides": 2}  # fmt: skip
    _, performance = perform()
    assert presenter_view(performance, 7.0)["current"] == "Second"
    assert presenter_view(performance, 7.0)["on_slide"] == pytest.approx(0.5)
