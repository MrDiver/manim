"""The player file: a recorded talk that plays without Python (apps/playerfile.py)."""

from __future__ import annotations

import json

import pytest

from manimx.apps.player import performance_wav
from manimx.apps.playerfile import KEYFRAME_SECONDS, export_player_file, read_player_file
from manimx.port import Changed, InProcessAdapter, NoPictures, Port, SceneUpdate, Seek
from manimx.renderer.config import RenderConfig

from test_performance_timeline import _talk

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


@pytest.fixture
def talk(tmp_path):
    _, performance = _talk()
    path = tmp_path / "talk.mxplayer"
    header = export_player_file(performance, path, config=CONFIG, fps=10.0)
    return performance, path, header


def test_the_file_holds_every_frame_the_talk_and_its_audio(talk) -> None:
    performance, path, header = talk
    read, look, audio, updates = read_player_file(path)
    assert read == json.loads(json.dumps(header))
    assert len(updates) == header["frames"] == int(header["duration"] * 10) + 1
    assert [v["name"] for v in header["visits"]] == ["Intro", "Second", "Intro"]
    assert header["names"] == ["Intro", "Second"] and header["size"] == [64, 36]
    assert audio == performance_wav(performance) and audio[:4] == b"RIFF"
    assert set(look) == {"background", "samples", "effects"}
    assert all(update.output == "player" for update in updates)


def test_a_new_stream_starts_at_every_visit_and_every_keyframe_interval(talk) -> None:
    _, path, header = talk
    _, _, _, updates = read_player_file(path)
    starts = [n for n, update in enumerate(updates) if update.start]
    assert starts == header["keyframes"] and starts[0] == 0
    assert max(b - a for a, b in zip(starts, [*starts[1:], len(updates)], strict=True)) <= KEYFRAME_SECONDS * 10
    visit_frames = {int(v["start"] * 10 + 0.999) for v in header["visits"]}
    assert visit_frames <= set(starts)  # each visit begins a stream


def test_the_file_shows_what_the_player_service_shows(talk) -> None:
    from manimx.apps.player import PlayerService

    performance, path, _ = talk
    _, _, _, updates = read_player_file(path)
    port = Port(PlayerService(performance, config=CONFIG), NoPictures())
    view = InProcessAdapter(port, draws=True)
    view.send(Seek(0.0))
    first = next(m for m in view.received if isinstance(m, SceneUpdate))
    assert first.views[0].update[2:] and updates[0].start and first.start
    assert isinstance(view.received[-1], Changed)
