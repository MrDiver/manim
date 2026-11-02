"""Holds bound to the performance audio: NLE retiming keeps picture and audio in sync."""

import numpy as np
import pytest
from talk import perform

from live.audio_sync import AudioMarks, mark_name, synced_timeline


@pytest.fixture(scope="module")
def session():
    return perform()


def clicks(performance):
    return [e.time for e in performance.events if e.kind == "click"]


def resume_times(clip):
    """Global start of every piece that waits for an audio mark."""
    return {s.waits_for: clip.segment_starts[i] for i, s in enumerate(clip.scene.segments)
            if s.waits_for and ":mark" in s.waits_for}


def frames_ok(timeline, end):
    for t in np.arange(0.0, end, 0.5):
        timeline.frame_at(t)


def test_unedited_matches_old_timeline(session):
    _, performance = session
    old, new = performance.timeline(), synced_timeline(performance)
    for t in np.arange(0.0, 16.0, 0.25):
        for a, b in zip(old.clips, new.clips):
            ca, cb = a.compiled_time(t), b.compiled_time(t)
            assert (ca is None) == (cb is None) or abs(t - b.start) < 1e-6 or abs(t - b.end) < 1e-6, t
            if ca is not None and cb is not None:
                assert cb == pytest.approx(ca, abs=1e-6), (t, b.name)


def test_set_speed_keeps_holds(session):
    _, performance = session
    timeline = synced_timeline(performance)
    first = timeline.clips[0]
    before = resume_times(first)
    end = first.end
    first.set_speed(2.0)
    assert resume_times(first) == pytest.approx(before)  # clicks stay on the audio
    assert first.end == pytest.approx(end)                 # the visit still lasts until its exit click
    c = clicks(performance)
    assert first.compiled_time(c[0] - 0.01) == pytest.approx(first.compiled_time(c[0] - 0.5))  # holding
    first.set_speed(0.25)  # slower than the hold: next piece starts late, never early
    assert all(first.segment_starts[i] >= v - 1e-9 for i, v in
               ((i, before[s.waits_for]) for i, s in enumerate(first.scene.segments) if s.waits_for in before))
    frames_ok(timeline, 16.0)


def test_set_scale_keeps_holds(session):
    _, performance = session
    timeline = synced_timeline(performance)
    first = timeline.clips[0]
    before = resume_times(first)
    first.set_scale(0, 0.5)
    assert resume_times(first) == pytest.approx(before)
    assert timeline.clips[1].start == pytest.approx(performance.visits[1].start)


def test_move_nudges_against_audio(session):
    _, performance = session
    timeline = synced_timeline(performance)
    clip = timeline.clips[1]
    clip.move(clip.start + 0.25)
    timeline.resolve()
    assert clip.start == pytest.approx(performance.visits[1].start + 0.25)
    # moving the audio moves every visit with it
    timeline.audio_clips[0].start = 3.0
    timeline.audio_changed()
    timeline.resolve()
    assert timeline.clips[0].start == pytest.approx(3.0)
    assert clip.start == pytest.approx(performance.visits[1].start + 3.25)
    assert resume_times(timeline.clips[0]) == pytest.approx({k: v + 3.0 for k, v in resume_times(synced_timeline(performance).clips[0]).items()})


def test_audio_cut_moves_picture(session):
    _, performance = session
    timeline = synced_timeline(performance)
    c = clicks(performance)
    gap_start, gap = c[0] - 0.6, 0.4  # cut a pause before the first click
    audio = timeline.audio_clips[0]
    right = audio.split(gap_start)
    right.cut_in += gap  # remove the gap ...
    timeline.audio_clips.append(right)  # ... and close it (right part stays at gap_start)
    timeline.audio_changed()
    timeline.resolve()
    first = timeline.clips[0]
    assert resume_times(first)[mark_name("ClickSlide#0", 1)] == pytest.approx(c[0] + 1 / 60 - gap, abs=1e-6)
    for clip, visit in zip(timeline.clips[1:], performance.visits[1:]):
        assert clip.start == pytest.approx(visit.start - gap)
    assert timeline.clips[-1].end == pytest.approx(performance.duration - gap)
    # a mark inside a cut snaps to the join
    t2 = synced_timeline(performance)
    a = t2.audio_clips[0]
    r = a.split(c[1] - 0.1)
    r.cut_in += 0.3
    t2.audio_clips.append(r)
    t2.audio_changed()
    t2.resolve()
    assert resume_times(t2.clips[0])[mark_name("ClickSlide#0", 2)] == pytest.approx(c[1] - 0.1)
    frames_ok(t2, 16.0)
