"""Performance.timeline(): a recorded talk as an ordinary Timeline."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from manimx.animation import Scene
from manimx.animation import runner as runner_module
from manimx.animation.audio import Sound
from manimx.animation.performance import Performance, PerformanceRecorder
from manimx.animation.presentation import Presentation, PresentationRunner
from manimx.animation.runner import Input, SceneRunner, VirtualClock
from manimx.userland import RIGHT, UP, Circle, Square
from manimx.userland.rate_functions import linear
from manimx.voice import Word

from test_performance import FakeMicrophone
from test_presentation import Talk

TONE = Sound(np.full(8000 * 3, 0.5, dtype=np.float32), 8000)
"""3 s of constant sound at 8 kHz."""


class Plain(Scene):
    def construct(self) -> None:
        square = Square(name="sq")
        self.add(square)
        self.play(square.animate.shift(RIGHT), run_time=1, rate=linear)


class Noisy(Scene):
    """A sound from 0 to 3 s, a cue at 0.25 s and an emit at 1 s."""

    def construct(self) -> None:
        circle = Circle(name="ci")
        self.add(circle)
        self.play_sound(TONE)
        self.wait(0.25)
        self.cue("built")
        self.play(circle.animate.shift(UP), run_time=0.75, rate=linear)
        self.emit("done")
        self.play(circle.animate.shift(RIGHT), run_time=1, rate=linear)


class Deck(Presentation):
    def construct(self) -> list[Scene]:
        return [Plain(), Noisy()]


def _talk() -> tuple[PresentationRunner, Performance]:
    """Intro with an input and a click, Second, back to Intro, end."""
    runner = PresentationRunner(Talk)
    recorder = PerformanceRecorder(runner, FakeMicrophone([b"\x00\x10" * 8000] * 5))
    runner.advance(to=1.5)
    recorder.poll()
    runner.input("key:space", 2.0)
    runner.advance(to=2.0)
    runner.next()
    runner.advance(to=3.5)
    recorder.poll()
    runner.next()
    runner.advance(to=4.5)
    recorder.poll()
    runner.back()
    runner.advance(to=5.0)
    recorder.poll()
    return runner, recorder.stop()


def _deck() -> Performance:
    """Noisy for 0.5 s, back to Plain, then Noisy again from its 0.5 s."""
    runner = PresentationRunner(Deck)
    runner.advance(to=1.0)
    runner.next()  # Noisy at 1.0
    runner.advance(to=1.5)
    runner.back()
    runner.advance(to=2.0)
    runner.next()  # Noisy again at 2.0, its clock at 0.5
    runner.advance(to=4.0)
    recorder_stop = PerformanceRecorder(runner)
    return recorder_stop.stop()


def _values(group) -> list[list[float]]:
    return [np.round(np.asarray(child.transform.matrix(), dtype=float), 6).tolist() for child in group.children]


def _live(performance: Performance, slide, k: int, local: float):
    """Slide ``k`` rebuilt on its own from its inputs, at its clock's ``local``."""
    runner = SceneRunner(slide, VirtualClock())
    for tick, name, value in performance.slide_inputs[k] or []:
        if tick * runner.dt <= local + 1e-9:
            runner.send(Input(name, value), tick=tick)
    runner.advance(local)
    return runner.live_frame()


def test_each_visit_is_one_clip_showing_what_was_live() -> None:
    _, performance = _talk()
    timeline = performance.timeline()
    assert len(timeline.clips) == len(performance.visits) == 3
    for t in np.arange(0.0, 5.0, 0.25):
        index = max(i for i, visit in enumerate(performance.visits) if visit.start <= t)
        visit = performance.visits[index]
        slide = Talk().slides()[visit.slide]
        expected = _values(_live(performance, slide, visit.slide, visit.local_start + t - visit.start))
        assert _values(timeline.state_at(t).children[-1]) == expected, t


def test_timeline_reuses_the_recorded_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, performance = _talk()
    made = []
    original = runner_module.SceneRunner.__init__
    monkeypatch.setattr(runner_module.SceneRunner, "__init__", lambda self, *a, **k: (made.append(1), original(self, *a, **k))[1])
    timeline = performance.timeline()
    assert not made
    for clip, visit in zip(timeline.clips, performance.visits, strict=True):
        assert clip.scene.plan is runner.runners[visit.slide].prepared.plan


def test_loaded_performance_replays_each_slide_once(tmp_path: Path) -> None:
    _, performance = _talk()
    performance.save(tmp_path / "talk.performance")
    loaded = Performance.load(tmp_path / "talk.performance")
    timeline = loaded.timeline(Talk)
    original = performance.timeline()
    for t in (0.5, 2.5, 4.0, 4.75):
        assert _values(timeline.state_at(t)) == _values(original.state_at(t))
    plans = {clip.scene.plan for clip in timeline.clips}
    assert len(plans) == 2  # Intro (two visits) and Second


def test_visits_carry_emits_cues_and_sounds() -> None:
    performance = _deck()
    timeline = performance.timeline()
    first, second = timeline.clips[1], timeline.clips[3]  # Plain, Noisy, Plain, Noisy
    assert any(cue.name == "built" for segment in first.scene.segments for cue in segment.cues)
    # The emit at Noisy's 1 s falls in its second visit: 2.0 + (1.0 - 0.5).
    assert timeline.event_times()[f"{second.name}:done"] == pytest.approx(2.5, abs=1e-6)
    # The sound started in the first visit plays on in the second, 0.5 s in.
    sounds = second.placed_sounds()
    assert len(sounds) == 1 and sounds[0][0] == pytest.approx(2.0) and sounds[0][1] == pytest.approx(0.5)
    audio = timeline.audio(0.0, 4.0, 8000)
    assert np.all(audio[int(1.05 * 8000) : int(1.45 * 8000)] > 0.4)
    assert np.all(audio[int(1.55 * 8000) : int(1.95 * 8000)] == 0.0)
    assert np.all(audio[int(2.05 * 8000) : int(3.95 * 8000)] > 0.4)


def test_audio_is_on_its_own_track_in_sync() -> None:
    _, performance = _talk()
    timeline = performance.timeline()
    (audio,) = timeline.audio_clips
    assert audio.start == pytest.approx(performance.audio.start)
    samples = timeline.audio(0.0, 5.0, 8000)
    assert np.all(samples[:8000] > 0.0)  # 0x1000 / 32768 = 0.125 from the first sample on


def test_kdenlive_export_has_a_stem_and_a_marker_per_visit(tmp_path: Path) -> None:
    from manimx.drivers.session import export_session

    _, performance = _talk()
    session = export_session(performance.timeline(), tmp_path / "talk.mp4", fps=15)
    assert len(session.stems) == 1 and session.stems[0].file.exists()
    otio = session.otio.read_text()
    assert json.loads(otio) and otio.count("Intro#") == 2 and otio.count("Second#") == 1


def test_transcript_is_on_the_presentation_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    from manimx.voice import alignment

    heard = [Word("hello", 0.5, 0.9), Word("world", 1.0, 1.4)]
    monkeypatch.setattr(alignment, "recognize", lambda sound, model, language: heard)
    monkeypatch.setattr(alignment, "trim_silence", lambda words, sound: words)
    _, performance = _talk()
    transcript = performance.transcript()
    assert [(w.text, w.start, w.end) for w in transcript.words] == [("hello", 0.5, 0.9), ("world", 1.0, 1.4)]


# -- retiming against the voice (audio marks) ---------------------------------


def _paused_talk() -> Performance:
    """Intro plays 1 s, the presenter talks until the click at 1.5 s, the
    rest plays 1 s and is held until Second at 3.0 s; the talk ends at 4.0 s."""
    runner = PresentationRunner(Talk)
    recorder = PerformanceRecorder(runner, FakeMicrophone([b"\x00\x10" * 8000] * 4))
    runner.advance(to=1.5)
    recorder.poll()
    runner.next()  # the click: Intro resumes on the voice at 1.5 s
    runner.advance(to=3.0)
    recorder.poll()
    runner.next()  # Second at 3.0 s
    runner.advance(to=4.0)
    recorder.poll()
    return recorder.stop()


CLICK = 1.5 + 1 / 60
"""Where Intro resumed in ``_paused_talk``: a click acts on the next tick."""


def _cut(timeline, start: float, length: float) -> None:
    """Cut ``length`` seconds out of the audio at ``start`` and close the gap."""
    (audio,) = timeline.audio_clips
    timeline.audio_clips.append(dataclasses.replace(audio, start=start, cut_in=start + length))
    audio.cut_out = start
    timeline.audio_changed()


def test_an_unedited_visit_resumes_on_its_click() -> None:
    timeline = _paused_talk().timeline()
    intro, second = timeline.clips
    assert intro.segment_starts[:2] == pytest.approx([0.0, CLICK])
    assert intro.end == pytest.approx(3.0) and second.start == pytest.approx(3.0)
    assert not intro.scales  # a hold is not a piece


def test_set_speed_scales_played_pieces_and_the_holds_absorb_it() -> None:
    timeline = _paused_talk().timeline()
    intro, second = timeline.clips
    intro.set_speed(2.0)
    assert intro.segment_starts[1] == pytest.approx(CLICK)  # still on the click
    assert intro.end == pytest.approx(3.0)
    assert intro.compiled_time(1.4) == pytest.approx(intro.compiled_time(0.6))  # holding
    intro.set_speed(0.25)  # slower than the hold: resumes late, never early
    assert intro.segment_starts[1] == pytest.approx(4.0)
    assert second.start == pytest.approx(3.0)


def test_set_scale_keeps_the_click_on_the_voice() -> None:
    timeline = _paused_talk().timeline()
    intro, second = timeline.clips
    intro.set_scale(0, 0.5)
    assert intro.segment_starts[1] == pytest.approx(CLICK)
    assert second.start == pytest.approx(3.0)


def test_move_nudges_a_visit_and_moving_the_audio_moves_every_visit() -> None:
    timeline = _paused_talk().timeline()
    intro, second = timeline.clips
    second.move(3.25)
    assert second.start == pytest.approx(3.25)
    timeline.audio_clips[0].start = 1.0
    timeline.audio_changed()
    timeline.resolve()
    assert intro.start == pytest.approx(1.0)
    assert intro.segment_starts[1] == pytest.approx(CLICK + 1.0)
    assert second.start == pytest.approx(4.25)  # the nudge stays


def test_cutting_a_pause_out_of_the_audio_moves_the_picture() -> None:
    timeline = _paused_talk().timeline()
    _cut(timeline, 1.1, 0.2)
    intro, second = timeline.clips
    assert intro.segment_starts[1] == pytest.approx(CLICK - 0.2)
    assert second.start == pytest.approx(2.8)
    assert second.end == pytest.approx(3.8)
    timeline.resolve()


def test_a_click_inside_cut_away_audio_snaps_to_the_join() -> None:
    timeline = _paused_talk().timeline()
    _cut(timeline, 1.4, 0.3)
    intro, _ = timeline.clips
    assert intro.segment_starts[1] == pytest.approx(1.4)
    timeline.resolve()
