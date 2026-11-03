"""Recording a Performance: save/load, replay, raw audio."""

from __future__ import annotations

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
    assert [e.kind for e in loaded.events] == ["slide", "input", "click", "next", "slide", "back", "slide"]


def test_replay_rebuilds_the_live_slides_exactly(tmp_path: Path) -> None:
    runner, performance = _present()
    performance.save(tmp_path / "p")
    rebuilt = replay(Talk, Performance.load(tmp_path / "p"))
    for k, live in enumerate(runner.runners):
        assert live is not None and rebuilt[k] is not None
        assert rebuilt[k].inputs == live.inputs
        assert _frame(rebuilt[k].live_frame()) == _frame(live.live_frame())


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
