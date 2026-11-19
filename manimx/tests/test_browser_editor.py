"""The editor in the page (apps/editor/browser.py), run natively: the same
API and port the server uses, with no HTTP, no threads and no pictures."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from manimx.apps.editor.api import project_files
import numpy as np

from manimx.animation.audio import Sound, use_decoder
from manimx.apps.editor.browser import BrowserEditor, register_sound, sound_files, unzip_project, zip_project
from manimx.cli import main


def write(path: Path, text: str) -> None:
    old = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text)
    stamp = max(path.stat().st_mtime_ns, old) + 10**9
    os.utime(path, ns=(stamp, stamp))


def scene(seconds: float) -> str:
    return f"from manimx import Scene\n\n\nclass Short(Scene):\n    def construct(self):\n        self.wait({seconds})\n"


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["new", "demo", "--resolution", "720p", "--manimx-source", "/opt/manimx"]) == 0
    root = tmp_path / "demo"
    write(root / "scenes" / "short.py", scene(2))
    data = json.loads((root / "manimx.json").read_text())
    data["scenes"] = {"Short": {"module": "scenes.short", "class": "Short"}}
    data["timeline"] = {"clips": [{"scene": "Short"}], "events": {}}
    write(root / "manimx.json", json.dumps(data))
    (root / ".venv").mkdir()
    (root / ".venv" / "huge.py").write_text("# not the project's")
    return root


@pytest.fixture
def page(root):
    sent: list = []
    editor = BrowserEditor(root, sent.append)
    yield editor, sent
    use_decoder(None)  # the page's decoder is for the page: ffmpeg again


def test_sounds_are_what_the_page_decoded(page, root) -> None:
    path = root / "assets" / "voice.webm"
    path.write_bytes(b"not decodable here")
    with pytest.raises(RuntimeError, match="has not decoded"):
        Sound.load(path)
    samples = np.linspace(-1, 1, 96, dtype="<f4")
    register_sound(str(path), samples.tobytes(), 48000)
    sound = Sound.load(path)
    assert sound.sample_rate == 48000 and sound.samples.shape == (48, 2)
    assert sound_files(root) == ["assets/voice.webm"]


def get(editor: BrowserEditor, target: str) -> tuple[int, object]:
    answer = editor.request("GET", target)
    return answer["status"], json.loads(answer["body"])


def post(editor: BrowserEditor, target: str, body: object | bytes) -> tuple[int, object]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    answer = editor.request("POST", target, data)
    return answer["status"], json.loads(answer["body"])


def test_the_page_gets_the_timeline_and_a_drawing_port(page) -> None:
    editor, sent = page
    status, timeline = get(editor, "/api/timeline")
    assert status == 200 and timeline["editable"] and timeline["duration"] == pytest.approx(2.0)
    kinds = [message[0] if isinstance(message, bytes) else json.loads(message)["type"] for message in sent]
    assert kinds[0] == 1  # a SceneUpdate: the page draws, no JPEG
    assert "Changed" in kinds


def test_an_edit_saves_at_once_and_is_named_for_the_store(page, root) -> None:
    editor, sent = page
    sent.clear()
    answer = editor.request("POST", "/api/clip", json.dumps({"index": 0, "start": 1.5}).encode())
    assert answer["status"] == 200 and json.loads(answer["body"])["ok"]
    assert json.loads((root / "manimx.json").read_text())["timeline"]["clips"][0]["start"] == 1.5
    assert answer["written"] == ["manimx.json"] and answer["removed"] == [] and answer["decode"] == []
    assert editor.request("GET", "/api/timeline")["written"] == []  # a question changes no file
    assert any(isinstance(message, str) and json.loads(message)["type"] == "Changed" for message in sent)


def test_the_code_tab_edits_scene_files_and_they_reload(page) -> None:
    editor, _ = page
    status, files = get(editor, "/api/files")
    assert files[0] == "manimx.json" and "scenes/short.py" in files
    assert all(not name.startswith(".venv") for name in files)
    answer = editor.request("GET", "/api/file?path=scenes/short.py")
    assert answer["status"] == 200 and b"wait(2)" in answer["body"]
    status, _ = post(editor, "/api/file?path=scenes/short.py", scene(5).encode())
    assert status == 200
    assert get(editor, "/api/timeline")[1]["duration"] == pytest.approx(5.0)


@pytest.mark.parametrize("path", ["../escape.py", "/etc/passwd.py", ".venv/x.py", "scenes/data.bin", ""])
def test_the_code_tab_stays_inside_the_project(page, path) -> None:
    editor, _ = page
    assert post(editor, f"/api/file?path={path}", b"x = 1\n")[0] == 400


def test_a_broken_scene_is_shown_and_fixed_by_saving(page) -> None:
    editor, _ = page
    post(editor, "/api/file?path=scenes/short.py", b"class Broken(\n")
    assert "SyntaxError" in get(editor, "/api/timeline")[1]["error"]
    post(editor, "/api/file?path=scenes/short.py", scene(3).encode())
    timeline = get(editor, "/api/timeline")[1]
    assert timeline["error"] is None and timeline["duration"] == pytest.approx(3.0)


def test_what_the_page_cannot_do_answers_instead_of_raising(page) -> None:
    editor, _ = page
    assert post(editor, "/api/render", {})[0] == 400  # no processes in the page
    assert get(editor, "/api/nothing")[0] == 404


def test_a_project_goes_in_and_out_as_a_zip(root, tmp_path) -> None:
    data = zip_project(root)
    target = tmp_path / "copy"
    written = unzip_project(data, target)
    assert "manimx.json" in written and "scenes/short.py" in written
    assert not (target / ".venv").exists()
    assert project_files(target) == project_files(root)


def test_one_failing_scene_leaves_the_others_playing(page, root) -> None:
    editor, _ = page
    write(root / "scenes" / "bad.py", "import no_such_module\n")
    data = json.loads((root / "manimx.json").read_text())
    data["scenes"]["Bad"] = {"module": "scenes.bad", "class": "Bad"}
    data["timeline"]["clips"].append({"scene": "Bad"})
    post(editor, "/api/file?path=manimx.json", json.dumps(data).encode())
    timeline = get(editor, "/api/timeline")[1]
    assert "no_such_module" in timeline["error"] and timeline["duration"] == pytest.approx(3.0)  # 2 s + an empty second


def test_the_explorer_renames_and_deletes_files(page, root) -> None:
    editor, _ = page
    post(editor, "/api/file?path=scenes/extra.py", b"x = 1\n")
    assert post(editor, "/api/file/rename?path=scenes/extra.py", b"scenes/other.py")[0] == 200
    assert (root / "scenes" / "other.py").exists() and not (root / "scenes" / "extra.py").exists()
    assert post(editor, "/api/file/rename?path=scenes/other.py", b"../out.py")[0] == 400
    deleted = editor.request("POST", "/api/file/delete?path=scenes/other.py", b"")
    assert deleted["status"] == 200 and deleted["removed"] == ["scenes/other.py"]
    assert "scenes/other.py" not in get(editor, "/api/files")[1]


def test_the_page_gets_a_thumbnail_to_draw(page) -> None:
    from manimx.port.messages import SceneUpdate

    editor, _ = page
    clip = get(editor, "/api/timeline")[1]["clips"][0]
    [(weight, first)] = editor.thumbnail(0, clip["scene"], 1.0)  # a frame: one render
    update = SceneUpdate.from_bytes(first)
    assert weight == 1.0 and update.start and len(update.views) == 1 and update.views[0].update
    assert update.output == f"thumbnail-{clip['scene']}"
    later = SceneUpdate.from_bytes(editor.thumbnail(0, clip["scene"], 1.5)[0][1])
    assert not later.start  # the page's renderer keeps the scene: only what changed
    editor.forget(f"thumbnail-{clip['scene']}")  # the page gave its renderer up
    assert SceneUpdate.from_bytes(editor.thumbnail(0, clip["scene"], 1.5)[0][1]).start
    assert editor.thumbnail(0, clip["scene"] + 1, 1.0) is None
    assert set(editor.preview_look()) == {"background", "samples", "effects"}


def test_a_thumbnail_request_says_what_to_draw(page) -> None:
    """The page's fetch of /api/thumbnail answers with a frame to draw:
    the page has no native renderer, so it draws and encodes it."""
    editor, _ = page
    clip = get(editor, "/api/timeline")[1]["clips"][0]
    answer = editor.request("GET", f"/api/thumbnail?clip=0&scene={clip['scene']}&at=1&w=64")
    draw = answer["draw"]
    assert answer["status"] == 200 and draw["target"] == f"thumbnail-{clip['scene']}"
    assert draw["width"] == 64 and draw["height"] == 36 and len(draw["renders"]) == 1
    gone = editor.request("GET", f"/api/thumbnail?clip=0&scene={clip['scene'] + 1}&at=1&w=64")
    assert gone["status"] == 400 and gone["draw"] is None


def test_an_uploaded_sound_is_named_for_decoding(page) -> None:
    editor, _ = page
    answer = editor.request("POST", "/api/asset?name=voice.webm", b"webm bytes")
    assert answer["status"] == 200, answer["body"]
    assert answer["decode"] == answer["written"] and answer["decode"][0].endswith(".webm")


def test_the_status_bar_asks_for_cpu_memory_and_tasks(page) -> None:
    editor, _ = page
    status, answer = get(editor, "/api/status")
    assert status == 200 and answer["tasks"] == [] and "cpu" in answer and "memory" in answer


def test_the_page_renders_the_timeline_frame_by_frame(page) -> None:
    """In a page there is no `manimx render`: Python gives the page the
    render's frames as SceneUpdates and its sound, the page draws and
    encodes them (views/export.js)."""
    from manimx.port.messages import SceneUpdate

    editor, _ = page
    plan = editor.export_start()
    assert plan["frames"] >= 2 and plan["fps"] > 0 and plan["width"] > 0
    assert set(plan["look"]) == {"background", "samples", "effects"}
    renders = editor.export_frame(0)
    assert sum(weight for weight, _ in renders) == pytest.approx(1.0)
    first = SceneUpdate.from_bytes(renders[0][1])
    assert first.output == "export" and first.start and first.views
    second = SceneUpdate.from_bytes(editor.export_frame(1)[0][1])
    assert not second.start  # the same stream goes on
    audio = np.frombuffer(editor.export_audio(), dtype=np.float32)
    assert len(audio) == 2 * round(plan["frames"] / plan["fps"] * plan["sample_rate"])


def test_a_render_in_the_page_has_the_renders_of_motion_blur(page, root) -> None:
    """With motion blur on, a frame is several renders over the shutter,
    as natively (renderer/samples.py)."""
    from manimx.port.messages import SceneUpdate

    editor, _ = page
    data = json.loads((root / "manimx.json").read_text())
    data.setdefault("effects", {})["motion_blur"] = {"enabled": True, "shutter_angle": 180.0}
    data.setdefault("output", {})["samples"] = 4
    (root / "manimx.json").write_text(json.dumps(data))
    editor.export_start()
    renders = editor.export_frame(1)
    assert len(renders) == 4 and sum(weight for weight, _ in renders) == pytest.approx(1.0)
    # One stream for all renders: the first starts it, the others go on.
    assert [SceneUpdate.from_bytes(update).start for _, update in renders] == [True, False, False, False]
