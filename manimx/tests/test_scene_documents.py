"""Scene documents: scenes as data, compiled like code (manimx.sources.document)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from manimx.animation.edit_layer import SetKeys
from manimx.cli import main
from manimx.port import Changed, InProcessAdapter, NoPictures, Port
from manimx.project import Project
from manimx.sources import NodeSpec, SceneDocument

TITLE = {
    "format": 1,
    "name": "Title",
    "duration": 3.0,
    "nodes": [{"name": "box", "kind": "Square", "args": {"side_length": 2, "fill_opacity": 1.0}}, {"name": "ring", "kind": "Circle", "args": {"radius": 1}}],
    "curves": [{"node": "box", "field": "position.x", "mode": "absolute", "keys": [[0.0, -3.0], [2.0, 3.0]]}],
}


def _node(prepared, name):
    return next(node for root in prepared.roots for node in root.family() if node.name == name)


def test_a_document_compiles_like_a_scene_with_its_keys() -> None:
    prepared = SceneDocument.from_json(TITLE).scene_class()().prepare()
    assert prepared.duration == pytest.approx(3.0)
    for t, x in ((0.0, -3.0), (1.0, 0.0), (2.5, 3.0)):  # linear between keys, held after
        prepared.evaluate(t)
        assert _node(prepared, "box").position.x.value == pytest.approx(x)
    prepared.evaluate(1.0)
    assert _node(prepared, "ring").position.x.value == 0.0  # no keys: still


def test_a_document_round_trips_and_names_only_node_classes() -> None:
    document = SceneDocument.from_json(TITLE)
    assert SceneDocument.from_json(json.loads(json.dumps(document.to_json()))).to_json() == document.to_json()
    with pytest.raises(ValueError, match="cannot make a 'open'"):
        SceneDocument("Bad", 1.0, [NodeSpec("x", "open")]).scene_class()().prepare()
    with pytest.raises(ValueError, match="format"):
        SceneDocument.from_json({**TITLE, "format": 99})


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    assert main(["new", "demo", "--example", "--resolution", "720p", "--manimx-source", "/opt/manimx"]) == 0
    monkeypatch.chdir(tmp_path / "demo")
    return tmp_path / "demo"


def test_generate_scene_document_registers_it_and_it_builds_on_the_timeline(project) -> None:
    assert main(["generate", "scene", "title", "--kind", "document"]) == 0
    data = json.loads((project / "manimx.json").read_text())
    assert data["scenes"]["Title"] == {"document": "scenes/title.scene.json"}
    loaded = Project.load(project)
    assert loaded.scene_class("Title").__name__ == "Title"
    assert loaded.module_file("Title") == (project / "scenes" / "title.scene.json").resolve()
    timeline = loaded.build_timeline()
    assert "Title" in [clip.name for clip in timeline.clips]


def test_the_dope_sheet_edits_a_documents_keys_in_the_document(project) -> None:
    from manimx.apps.dopesheet import DopeSheetService

    assert main(["generate", "scene", "title", "--kind", "document"]) == 0
    scene = Project.load(project).scene_class("Title")
    port = Port(DopeSheetService(scene, project), NoPictures())
    view = InProcessAdapter(port, draws=True)
    view.send(SetKeys("box", "position.y", ((0.0, 0.0), (1.0, 2.0))))
    saved = json.loads((project / "scenes" / "title.scene.json").read_text())
    assert saved["curves"] == [{"node": "box", "field": "position.y", "mode": "absolute", "keys": [[0.0, 0.0], [1.0, 2.0]]}]
    assert not (project / "edits").exists()  # no sidecar: the document holds its keys
    assert [c["field"] for c in [m for m in view.received if isinstance(m, Changed)][-1].state["curves"]] == ["position.y"]
    prepared = Project.load(project).scene_class("Title")().prepare()  # read back from the file
    prepared.evaluate(1.0)
    assert _node(prepared, "box").position.y.value == pytest.approx(2.0)


def test_a_presentation_can_show_a_document_scene(project) -> None:
    assert main(["generate", "scene", "title", "--kind", "document"]) == 0
    assert main(["generate", "presentation", "talk"]) == 0
    names = Project.load(project).presentation_class("Talk")().slides()
    assert "Title" in [type(slide).__name__ for slide in names]


def test_nodes_and_length_of_a_document_are_set_in_the_dope_sheet(project) -> None:
    from manimx.apps.dopesheet import WIRE, AddNode, DopeSheetService, RemoveNode, SetDuration

    assert main(["generate", "scene", "title", "--kind", "document"]) == 0
    scene = Project.load(project).scene_class("Title")
    view = InProcessAdapter(Port(DopeSheetService(scene, project), NoPictures()), draws=True)
    view.send(AddNode("ring", "Circle", {"radius": 0.5}))
    view.send(SetDuration(5.0))
    state = [m for m in view.received if isinstance(m, Changed)][-1].state
    assert state["document"]["nodes"] == ["box", "ring"] and state["duration"] == pytest.approx(5.0)
    assert "ring" in {row["node"] for row in state["rows"]}
    view.send(RemoveNode("box"))
    saved = json.loads((project / "scenes" / "title.scene.json").read_text())
    assert [n["name"] for n in saved["nodes"]] == ["ring"] and saved["duration"] == 5.0
    with pytest.raises(ValueError, match="cannot make"):
        view.send(AddNode("x", "os", {}))
    assert WIRE.decode(WIRE.encode(AddNode("a", "Square", {"side_length": 1}))) == AddNode("a", "Square", {"side_length": 1})
