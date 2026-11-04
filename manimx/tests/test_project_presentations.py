"""Presentations in a project: generated, registered in manimx.json, and
presented with the project's import path and settings."""

import json
from pathlib import Path

import pytest
from manimx.animation.presentation import Presentation
from manimx.cli import main
from manimx.project import Project, ProjectError


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["new", "demo", "--example", "--resolution", "720p", "--manimx-source", "/opt/manimx"]) == 0
    monkeypatch.chdir(tmp_path / "demo")
    return tmp_path / "demo"


def test_generate_presentation_registers_a_deck_of_the_projects_scenes(project, capsys) -> None:
    assert main(["generate", "presentation", "talk"]) == 0
    data = json.loads((project / "manimx.json").read_text())
    assert data["presentations"] == {"Talk": {"module": "scenes.talk", "class": "Talk"}}
    assert [clip["scene"] for clip in data["timeline"]["clips"]] == ["Intro", "Bounce"]  # a deck is not a clip
    deck = Project.load(project).presentation_class("Talk")
    assert issubclass(deck, Presentation)
    assert [type(slide).__name__ for slide in deck().slides()] == ["Intro", "Bounce"]
    assert main(["generate", "presentation", "talk"]) != 0  # taken
    assert main(["generate", "presentation", "intro"]) != 0  # a scene's name


def test_an_unknown_presentation_names_the_known_ones(project) -> None:
    main(["generate", "presentation", "talk"])
    with pytest.raises(ProjectError, match="no presentation named 'Tlak'") as error:
        Project.load(project).presentation_class("Tlak")
    assert "Talk" in (error.value.hint or "")


def test_present_takes_the_project_deck_its_import_path_and_settings(project) -> None:
    from manimx.web.present import make_port

    main(["generate", "presentation", "talk"])
    data = json.loads((project / "manimx.json").read_text())
    data["output"]["background"] = "#123456"
    (project / "manimx.json").write_text(json.dumps(data))
    port = make_port("Talk", project, width=320)
    assert port.runner.names == ["Intro", "Bounce"]
    assert port.config.background_color == "#123456"
    assert (port.audience.pixel_width, port.audience.pixel_height) == (320, 180)
    assert make_port("scenes.talk:Talk", project).runner.names == ["Intro", "Bounce"]  # module:Name finds the project's modules
    assert make_port("Bounce", project).runner.names == ["Bounce"]  # a scene alone
