import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from edit_layer import EditCurve, EditLayer, apply_edit_layer, node_keys  # noqa: E402
from manimx.animation import Scene  # noqa: E402
from manimx.animation.signals.signal_tracks import Change  # noqa: E402
from manimx.userland import RIGHT, Circle, Square  # noqa: E402


def scene(extra: bool):
    class Demo(Scene):
        def construct(self):
            if extra:  # the user inserts a node in code, before the others
                self.add(Square())
            square = Square()
            circle = Circle(name="ball")
            self.add(square, circle)
            self.play(square.animate.shift(RIGHT), run_time=1)
            self.wait(3)

    return Demo().prepare()


LAYER = EditLayer(
    "Demo",
    [
        EditCurve("ball", "position.y", [(1.0, 0.0), (2.0, 2.0)]),
        EditCurve("Square#0", "position.y", [(0.0, 0.0), (2.0, 1.0)], Change.RELATIVE),
        EditCurve("camera", "position.x", [(0.0, 0.0), (4.0, 3.0)]),
    ],
)


def y(prepared, key, t):
    prepared.evaluate(t)
    return float(node_keys(prepared)[key].position.y.value)


def test_named_node_survives_insert(tmp_path):
    LAYER.save(tmp_path / "Demo.edits.json")
    layer = EditLayer.load(tmp_path / "Demo.edits.json")
    for extra in (False, True):
        prepared = scene(extra)
        assert apply_edit_layer(prepared, layer) == []
        assert y(prepared, "ball", 1.5) == pytest.approx(1.0)
        assert y(prepared, "ball", 3.0) == pytest.approx(2.0)  # holds after last key


def test_relative_offset_adds_to_code():
    prepared = scene(False)
    apply_edit_layer(prepared, LAYER)
    prepared.evaluate(2.0)
    square = node_keys(prepared)["Square#0"]
    assert float(square.position.x.value) == pytest.approx(1.0)  # code shift kept
    assert float(square.position.y.value) == pytest.approx(1.0)  # edit offset


def test_camera_keys():
    prepared = scene(True)
    apply_edit_layer(prepared, LAYER)
    prepared.evaluate(2.0)
    assert float(prepared.camera.position.x.value) == pytest.approx(1.5)


def test_core_plan_agrees():
    """state_at (Rust core, Keyframes data form) gives the same values."""
    prepared = scene(True)
    apply_edit_layer(prepared, LAYER)
    ball = node_keys(prepared)["ball"].uid

    def walk(n):
        yield n
        yield from (m for c in getattr(n, "children", ()) for m in walk(c))

    for t, expected in ((1.5, 1.0), (3.0, 2.0)):
        (node,) = [n for n in walk(prepared.state_at(t)) if n.uid == ball]
        assert node.transform.position[1] == pytest.approx(expected)
    assert prepared.frame_at(2.0)[0].camera.transform.position[0] == pytest.approx(1.5)


def test_unnamed_index_key_shifts_on_same_class_insert():
    """The documented weakness: an inserted Square takes Square#0."""
    prepared = scene(True)
    apply_edit_layer(prepared, LAYER)
    keys = node_keys(prepared)
    assert keys["Square#1"] is not None
    assert y(prepared, "Square#1", 2.0) == pytest.approx(0.0)  # edit moved to the new Square
