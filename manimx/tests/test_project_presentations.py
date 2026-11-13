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
    from manimx.apps.presentation import make_service

    main(["generate", "presentation", "talk"])
    data = json.loads((project / "manimx.json").read_text())
    data["output"]["background"] = "#123456"
    (project / "manimx.json").write_text(json.dumps(data))
    service = make_service("Talk", project, width=320)
    assert service.runner.names == ["Intro", "Bounce"]
    assert service.config.background_color == "#123456"
    assert (service.audience.pixel_width, service.audience.pixel_height) == (320, 180)
    assert make_service("scenes.talk:Talk", project).runner.names == ["Intro", "Bounce"]  # module:Name finds the project's modules
    assert make_service("Bounce", project).runner.names == ["Bounce"]  # a scene alone


def test_saving_a_slide_rebuilds_it_at_the_same_step_and_a_broken_save_is_reported(project) -> None:
    from manimx.animation.runner import VirtualClock
    from manimx.apps.presentation import make_service, watch
    from manimx.port import NoPictures, Port

    main(["generate", "presentation", "talk"])
    clock = VirtualClock()
    service = make_service("Talk", project, width=64, clock=clock)
    port = Port(service, NoPictures())
    reloader = watch(port, project, "Talk")
    clock.time = 1.0
    port.tick()
    intro = project / "scenes" / "intro.py"
    source = intro.read_text()
    intro.write_text(source.replace("class Intro(Scene):", 'class Intro(Scene):\n    """Edited notes."""'))
    assert reloader.check()
    assert service.runner.notes[0] == "Edited notes."
    assert service.runner.visits[-1].local_start == pytest.approx(1.0)  # the same moment of the slide
    intro.write_text(source.replace("def construct(self) -> None:", "def construct(self) -> None:\n        1 / 0"))
    assert reloader.check()
    assert "ZeroDivisionError" in service.error and service.runner.notes[0] == "Edited notes."  # kept
    intro.write_text(source)
    assert reloader.check()
    assert service.error is None


def test_a_presentation_renders_as_a_video_and_previews_with_reload(project, monkeypatch) -> None:
    from manimx.apps.editor import ProjectReloader

    main(["generate", "presentation", "talk"])
    timeline = Project.load(project).presentation_timeline("Talk")
    assert [clip.name for clip in timeline.clips] == ["Intro", "Bounce"]
    assert main(["render", "Talk", "--width", "64", "--height", "36", "--fps", "5", "--samples", "1", "--png"]) == 0
    assert any((project / "renders" / "Talk").iterdir())
    built: list = []

    class Server:  # what the reloader hands a rebuilt timeline to
        def replace(self, timeline, settings):
            built.append(timeline)

        def report(self, error):
            built.append(error)

    reloader = ProjectReloader(Server(), project, lambda p: None, build=lambda p: p.presentation_timeline("Talk"))  # type: ignore[arg-type]
    reloader.reload()
    assert [clip.name for clip in built[-1].clips] == ["Intro", "Bounce"]
