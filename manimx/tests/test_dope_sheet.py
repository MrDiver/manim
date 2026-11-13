"""The dope sheet's port: SetKeys up, Changed and Frame down, undo/redo, sidecar."""

import json

import pytest

from manimx.animation import Scene
from manimx.animation.edit_layer import RemoveCurve, SetKeys
from manimx.renderer.config import RenderConfig
from manimx.userland import RIGHT, Circle, Square
from manimx.apps.dopesheet import WIRE, DopeSheetService, Reattach, Redo, Undo
from manimx.drivers.pictures import JpegPictures
from manimx.port import Changed, Frame, InProcessAdapter, Port, Seek


class Demo(Scene):
    def construct(self):
        square = Square()
        self.add(square, Circle(name="ball"))
        self.play(square.animate.shift(RIGHT), run_time=1)
        self.wait(3)


def open_sheet(tmp_path):
    port = Port(DopeSheetService(Demo, tmp_path, config=RenderConfig(pixel_width=64, pixel_height=36)), JpegPictures())
    return port, InProcessAdapter(port)


def last(view, kind):
    return next(m for m in reversed(view.received) if isinstance(m, kind))


def test_a_new_view_gets_a_picture_and_the_rows(tmp_path):
    _, view = open_sheet(tmp_path)
    state = last(view, Changed).state
    assert isinstance(last(view, Frame).image, bytes)
    assert {"ball", "Square#0", "camera"} <= {row["node"] for row in state["rows"]}
    assert state["duration"] == pytest.approx(4.0)
    assert state["can_undo"] is False


def test_set_keys_changes_the_picture_at_once_and_autosaves(tmp_path):
    _, view = open_sheet(tmp_path)
    view.send(Seek(1.5))
    before = last(view, Frame).image
    view.send(SetKeys("ball", "position.y", ((1.0, 0.0), (2.0, 2.0))))
    assert last(view, Frame).image != before
    saved = json.loads((tmp_path / "edits" / "Demo.json").read_text())
    assert saved["curves"][0]["keys"] == [[1.0, 0.0], [2.0, 2.0]]
    ball = next(row for row in last(view, Changed).state["rows"] if row["node"] == "ball")
    assert ball["curves"] == [{"field": "position.y", "mode": "absolute", "keys": [[1.0, 0.0], [2.0, 2.0]]}]


def test_undo_and_redo(tmp_path):
    _, view = open_sheet(tmp_path)
    view.send(SetKeys("ball", "position.y", ((0.0, 1.0),)))
    view.send(SetKeys("ball", "position.y", ((0.0, 5.0),)))
    view.send(Undo())
    assert last(view, Changed).state["curves"][0]["keys"] == [[0.0, 1.0]]
    view.send(Undo())
    assert last(view, Changed).state["curves"] == []
    assert json.loads((tmp_path / "edits" / "Demo.json").read_text())["curves"] == []
    view.send(Redo())
    view.send(Redo())
    state = last(view, Changed).state
    assert state["curves"][0]["keys"] == [[0.0, 5.0]]
    assert state["can_redo"] is False


def test_orphans_are_shown_and_reattach_in_one_undo_step(tmp_path):
    _, view = open_sheet(tmp_path)
    view.send(SetKeys("gone", "position.y", ((0.0, 1.0),)))
    assert last(view, Changed).state["orphans"] == [{"node": "gone", "field": "position.y", "mode": "absolute", "keys": [[0.0, 1.0]]}]
    view.send(Reattach("gone", "position.y", "ball", "position.x"))
    state = last(view, Changed).state
    assert state["orphans"] == []
    assert [(c["node"], c["field"]) for c in state["curves"]] == [("ball", "position.x")]
    view.send(Undo())
    assert [c["node"] for c in last(view, Changed).state["orphans"]] == ["gone"]


def test_wire_form_round_trips():
    for message in (SetKeys("ball", "alpha", ((0.0, 1.0), (1.0, 0.5))), RemoveCurve("ball", "alpha"), Undo(), Redo(), Seek(2.0), Reattach("a", "x", "b", "y")):
        assert WIRE.decode(WIRE.encode(message)) == message
