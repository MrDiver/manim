"""Items 2–7 of the integration brief (run: pytest --no-cov in this folder)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import talk
from talk import GameSlide, Talk, WidgetSlide, perform

import live.runner as runner_module
from live import (
    EditCurve,
    EditLayer,
    Input,
    Player,
    SceneRunner,
    VirtualClock,
    apply_edit_layer,
    node_keys,
    offline_timeline,
    presenter_view,
)
from manimx.animation.signals.signal_tracks import Change

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
GPU = os.environ.get("VK_ICD_FILENAMES")


def walk(node):
    yield node
    for child in getattr(node, "children", ()) or ():
        yield from walk(child)


def frame_values(root) -> dict:
    """uid -> (position, alpha) of every node of a render tree."""
    out = {}
    for node in walk(root):
        transform = getattr(node, "transform", None)
        position = None if transform is None else tuple(np.round(np.asarray(transform.position, float), 6))
        out[node.uid] = (position, round(float(getattr(node, "alpha", 1.0)), 6))
    return out


def timeline_values(timeline, t):
    return [frame_values(view.root) for view in timeline.frame_at(t)]


@pytest.fixture(scope="module")
def session():
    return perform()


# 2. widgets -------------------------------------------------------------------------------


def test_slider_continuous_and_discrete():
    runner = SceneRunner(WidgetSlide(), VirtualClock())
    slide = runner.scene
    runner.advance(to=1.0)
    runner.send(Input("widget:speed", 1.8))
    runner.advance(to=2.0)
    prepared = runner.prepared
    clip = runner.clip
    tick = runner.inputs[0][0] * runner.dt
    plan = prepared.plan

    def value(signal, t):
        c = clip.compiled_time(t)
        plan.evaluate(prepared.duration if c is None else c)  # past the Log's end: it holds
        return float(plan.value(signal))

    assert value(slide.speed.value, tick - 0.05) == pytest.approx(1.0)
    assert value(slide.speed.value, tick + 0.01) == pytest.approx(1.8)  # set at now
    assert value(slide.dot.position.y, tick + 0.01) == pytest.approx(0.8)  # DerivedSignal follows
    assert value(slide.speed.knob.position.x, tick + 0.01) == pytest.approx(-1.5 + 3 * 0.9)
    assert value(slide.circle.position.x, tick - 0.05) == pytest.approx(-3.0)
    assert value(slide.circle.position.x, tick + 0.2) == pytest.approx(-2.75)  # handler animates from now
    assert value(slide.circle.position.x, tick + 0.6) == pytest.approx(-2.5)


# 3. the presentation ------------------------------------------------------------------------


def test_performance_session(session):
    p, performance = session
    kinds = [(e.kind, e.slide) for e in performance.events if e.kind != "input"]
    assert kinds == [("slide", 0), ("click", 0), ("click", 0), ("next", 0), ("slide", 1), ("next", 1), ("slide", 2),
                     ("back", 2), ("slide", 1), ("next", 1), ("slide", 2)]  # fmt: skip
    names = {e.name for e in performance.events if e.kind == "input"}
    assert {"widget:speed", "key:left", "key:right"} <= names
    assert [v.slide for v in performance.visits] == [0, 1, 2, 1, 2]
    assert performance.visits[4].local_start == pytest.approx(0.5)  # forward again continues
    game = p.runner(2)
    assert game.game is None and game.timeline.event_times()["pong:end"] > 0
    assert performance.audio.duration == pytest.approx(16.0)
    assert presenter_view(performance, 6.0)["current"] == "WidgetSlide"
    assert presenter_view(performance, 6.0)["notes"] == "Drag the speed slider."


def test_offline_timeline():
    timeline = offline_timeline(Talk)
    timeline.resolve()
    assert timeline.duration == pytest.approx(5.0 + 0.5 + 1.5)  # clicks wait 1 s, game 0 s, outro 1 s


def test_timeline_shows_what_was_live(session):
    _, performance = session
    timeline = performance.timeline()
    for t in np.arange(0.0, 16.0, 0.25):
        visit = performance.visit_at(t)
        log, live = performance.logs[visit.slide], performance.live_clips[visit.slide]
        local = visit.local_start + (t - visit.start)
        c = live.compiled_time(local)
        expected = frame_values(log.plan.state_at(log.duration if c is None else c))
        clip = timeline.clips[performance.visits.index(visit)]  # at a cut both clips show
        got = frame_values(clip.scene.plan.state_at(clip.compiled_time(t)))
        assert got == expected, t


# 4. design.md §6 gaps 1–3 -------------------------------------------------------------------


def test_visit_carries_emits_cues_sounds(session):
    _, performance = session
    timeline = performance.timeline()
    events = timeline.event_times()
    clicks = [e.time for e in performance.events if e.kind == "click"]
    # emit after the third build: second click (stamped one tick later) + 1 s
    assert events["clickslide:done"] == pytest.approx(clicks[1] + 1 / 60 + 1.0, abs=1e-6)
    first = timeline.clips[0]
    assert any(cue.name == "built" for s in first.scene.segments for cue in s.cues)
    assert first.placed_sounds() and first.placed_sounds()[0][0] == pytest.approx(0.0)
    assert np.any(timeline.audio(0.0, 0.5))


def test_visit_is_one_clip_and_move_moves_it(session):
    _, performance = session
    timeline = performance.timeline()
    assert len(timeline.clips) == len(performance.visits)
    first = timeline.clips[0]
    before = {t: first.compiled_time(t) for t in (0.5, 1.2, 2.0, 3.5, 4.5)}
    first.move(20.0)
    for t, c in before.items():
        assert first.compiled_time(20.0 + t) == pytest.approx(c, abs=1e-5)
    assert timeline.event_times()["clickslide:done"] > 20.0


def test_timeline_reuses_logs(session, monkeypatch):
    _, performance = session
    made = []
    original = runner_module.SceneRunner.__init__
    monkeypatch.setattr(runner_module.SceneRunner, "__init__", lambda self, *a, **k: (made.append(1), original(self, *a, **k)))
    timeline = performance.timeline()
    assert not made
    for clip, visit in zip(timeline.clips, performance.visits):
        assert clip.scene.placements is performance.logs[visit.slide].placements
        assert clip.scene.plan is performance.logs[visit.slide].plan


# 5. render -------------------------------------------------------------------------------------


@pytest.mark.skipif(not GPU, reason="GPU: set VK_ICD_FILENAMES")
def test_render_talk(session):
    from PIL import Image

    from manimx.drivers import RenderSettings, VideoFile, render
    from manimx.drivers.session import export_session
    from manimx.drivers.stills import render_image
    from manimx.renderer.config import RenderConfig

    _, performance = session
    timeline = performance.timeline()
    config = RenderConfig(pixel_width=320, pixel_height=180)
    stats = render(timeline, VideoFile(OUT / "talk.mp4"), RenderSettings(config=config, fps=15))
    assert stats.frames == 241 and (OUT / "talk.mp4").stat().st_size > 1000
    session_files = export_session(timeline, OUT / "talk.mp4", fps=15)
    assert json.loads(session_files.otio.read_text())
    for name, t in (("slide1_click.png", 4.5), ("slide2_widget.png", 7.0), ("slide3_game.png", 11.0)):
        Image.fromarray(render_image(timeline, t, config)).save(OUT / name)


# 6. NLE edits and the Player ---------------------------------------------------------------------


def test_nle_edits_stay_valid(session):
    _, performance = session
    timeline = performance.timeline()
    clips = timeline.clips
    clips[1].set_scale(0, 2.0)  # WidgetSlide's first piece plays at half speed
    clips[4].move(30.0)
    timeline.resolve()
    first_piece = clips[1].scene.segments[0].duration  # grown by the drag fragments
    assert clips[1].end == pytest.approx(7.5 + first_piece, abs=1e-5)
    assert clips[4].start == 30.0 and clips[4].end == pytest.approx(30.0 + 7.5, abs=1e-5)
    for t in np.arange(0.0, 38.0, 0.5):
        timeline.frame_at(t)


def test_player_excursion_restores_frames(session):
    _, performance = session
    player = Player(performance)
    for t, inputs in ((6.2, [Input("widget:speed", 0.1), Input("widget:speed", 1.9)]),
                      (10.0, [Input("key:left", True), Input("key:right", True)])):
        before = timeline_values(player.timeline, t)
        excursion = player.pause(t)
        fork = excursion.runner
        live_now = frame_values(fork.live_frame())
        for item in inputs:
            excursion.send(item)
            excursion.advance(0.3)
        assert frame_values(fork.live_frame()) != live_now  # the excursion changed something
        assert player.play() == t
        assert timeline_values(player.timeline, t) == before
        if GPU:
            from manimx.drivers.stills import render_image
            from manimx.renderer.config import RenderConfig

            config = RenderConfig(pixel_width=160, pixel_height=90)
            a = render_image(player.timeline, t, config)
            assert np.array_equal(a, render_image(player.timeline, t, config))


def test_excursion_fork_matches_performance_at_pause(session):
    _, performance = session
    player = Player(performance)
    for t in (6.2, 9.5, 12.0):
        excursion = player.pause(t)
        expected = timeline_values(player.timeline, t)[0]
        got = frame_values(excursion.runner.live_frame())
        common = set(got) & set(expected)
        for uid in common:
            if got[uid][0] is not None:
                assert np.allclose(got[uid][0], expected[uid][0], atol=0.07), (t, uid)  # within one tick of motion
        player.play()


# 7. the edit layer over a replayed game -------------------------------------------------------------


def test_edit_curve_on_game_ball_lands_after_rerun(session, tmp_path):
    _, performance = session
    layer = EditLayer("GameSlide", [
        EditCurve("ball", "position.y", [(1.0, 0.0), (3.0, 1.0)], Change.RELATIVE),
        EditCurve("title", "position.x", [(0.0, 0.0), (0.4, 2.0)]),
    ])  # fmt: skip
    layer.save(tmp_path / "GameSlide.json")
    layer = EditLayer.load(tmp_path / "GameSlide.json")
    baseline = performance.replay_slide(2, performance.visits[-1].local_end).prepared
    for run in range(2):  # re-running gives the same Log; the curves land each time
        prepared = performance.replay_slide(2, performance.visits[-1].local_end).prepared
        assert apply_edit_layer(prepared, layer) == []
        ball = node_keys(prepared)["ball"]
        base_ball = node_keys(baseline)["ball"]
        for t in (1.5, 2.0, 2.9):
            baseline.plan.evaluate(t)
            prepared.plan.evaluate(t)
            offset = (t - 1.0) / 2.0
            assert float(prepared.plan.value(ball.position.y)) == pytest.approx(float(baseline.plan.value(base_ball.position.y)) + offset)
        prepared.plan.evaluate(0.2)
        assert float(prepared.plan.value(node_keys(prepared)["title"].position.x)) == pytest.approx(1.0)
