"""Recording a Performance: save/load, replay, raw audio."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from manimx.animation.performance import Performance, PerformanceRecorder, replay
from manimx.animation.presentation import PresentationRunner

from test_presentation import Talk


class FakeMicrophone:
    """Hands out fixed raw chunks, one per read."""

    sample_rate = 8000
    channels = 1
    sample_width = 2

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def read(self) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


def _present(audio: FakeMicrophone | None = None) -> tuple[PresentationRunner, Performance]:
    runner = PresentationRunner(Talk)
    runner.advance(to=0.5)
    recorder = PerformanceRecorder(runner, audio)
    runner.advance(to=1.5)
    recorder.poll()
    runner.input("key:space", 2.0)
    runner.advance(to=2.0)
    runner.next()
    runner.advance(to=3.0)
    recorder.poll()
    runner.next()
    runner.advance(to=4.0)
    runner.back()
    runner.advance(to=4.25)
    runner.back()  # undo Intro's click
    runner.advance(to=4.5)
    recorder.poll()
    return runner, recorder.stop()


def _frame(live) -> list[list[float]]:
    return [np.round(np.asarray(child.transform.matrix(), dtype=float), 9).tolist() for child in live.children]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    _, performance = _present(FakeMicrophone([b"\x01\x00\x02\x00", b"\x03\x00"]))
    path = tmp_path / "talk.performance"
    performance.save(path)
    loaded = Performance.load(path)
    assert loaded == performance
    assert [e.kind for e in loaded.events] == ["slide", "input", "click", "next", "slide", "back", "slide", "back", "slide"]


def test_replay_rebuilds_the_live_slides_exactly(tmp_path: Path) -> None:
    runner, performance = _present()
    performance.save(tmp_path / "p")
    rebuilt = replay(Talk, Performance.load(tmp_path / "p"))
    assert len(rebuilt) == len(runner.visit_runners) == 4  # one run per visit
    for number, live in enumerate(runner.visit_runners):
        assert rebuilt[number].inputs == live.inputs
        assert _frame(rebuilt[number].live_frame()) == _frame(live.live_frame())


def test_a_format_1_recording_still_replays(tmp_path: Path) -> None:
    """Format 1 kept one run per slide; each visit is a stretch of it."""
    meta = {
        "format": 1,
        "presentation": "test_presentation:Talk",
        "visits": [
            {"slide": 0, "start": 0.0, "local_start": 0.0, "end": 2.0, "local_end": 2.0},
            {"slide": 1, "start": 2.0, "local_start": 0.0, "end": 3.0, "local_end": 1.0},
            {"slide": 0, "start": 3.0, "local_start": 2.0, "end": None, "local_end": None},
        ],
        "events": [],
        "slide_inputs": [[[60, "key:space", 2.0]], []],
        "local_now": [2.5, 1.0],
        "audio_start": None,
    }
    with zipfile.ZipFile(tmp_path / "old.performance", "w") as archive:
        archive.writestr("performance.json", json.dumps(meta))
    loaded = Performance.load(tmp_path / "old.performance")
    assert loaded.slides == 2
    assert [v.local_end for v in loaded.visits] == [2.0, 1.0, 2.5]
    assert loaded.visit_inputs == [[(60, "key:space", 2.0)], [], [(60, "key:space", 2.0)]]
    rebuilt = replay(Talk, loaded)
    assert [r.now for r in rebuilt] == [2.0, 1.0, 2.5]
    assert rebuilt[2].inputs == [(60, "key:space", 2.0)]


def test_raw_audio_is_kept_unchanged_and_aligned(tmp_path: Path) -> None:
    microphone = FakeMicrophone([b"\x01\x00\x02\x00", b"", b"\xff\x7f"])
    _, performance = _present(microphone)
    assert not microphone.started
    performance.save(tmp_path / "p")
    audio = Performance.load(tmp_path / "p").audio
    assert audio is not None
    assert audio.data == b"\x01\x00\x02\x00\xff\x7f"
    assert (audio.sample_rate, audio.channels, audio.sample_width) == (8000, 1, 2)
    assert audio.start == 0.5  # the presentation time the recording began
    assert audio.time_of(2) == 0.5 + 2 / 8000
