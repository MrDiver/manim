"""The edit layer: hand-set keys over what the code does, sampled after prepare()."""

import pytest

from manimx.animation import Scene
from manimx.animation.edit_layer import EditLayer, RemoveCurve, SetKeys, apply_edit_layer, node_keys
from manimx.animation.signals.signal_tracks import Change
from manimx.userland import RIGHT, UP, Circle, Square


def demo(extra: bool = False, ball: bool = True):
    class Demo(Scene):
        def construct(self):
            if extra:  # the user inserts a node in code, before the others
                self.add(Square())
            square = Square()
            self.add(square)
            if ball:
                self.add(Circle(name="ball"))
            self.play(square.animate.shift(RIGHT), run_time=1)
            self.wait(3)

    return Demo().prepare()


def layer() -> EditLayer:
    edits = EditLayer("Demo")
    edits.run(SetKeys("ball", "position.y", ((1.0, 0.0), (2.0, 2.0))))
    edits.run(SetKeys("Square#0", "position.y", ((0.0, 0.0), (2.0, 1.0)), Change.RELATIVE))
    edits.run(SetKeys("camera", "position.x", ((0.0, 0.0), (4.0, 3.0))))
    return edits


def value(prepared, key, field, t):
    prepared.evaluate(t)
    return float(dict(node_keys(prepared)[key].render_fields())[field].value)


def test_set_keys_moves_the_node_and_undo_puts_it_back():
    edits = EditLayer("Demo")
    inverse = edits.run(SetKeys("ball", "position.y", ((1.0, 0.0), (2.0, 2.0))))
    prepared = demo()
    assert apply_edit_layer(prepared, edits) == []
    assert value(prepared, "ball", "position.y", 1.5) == pytest.approx(1.0)
    assert value(prepared, "ball", "position.y", 3.0) == pytest.approx(2.0)  # holds after the last key
    redo = edits.run(inverse)
    prepared = demo()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "ball", "position.y", 1.5) == pytest.approx(0.0)
    edits.run(redo)
    assert edits.curves[0].keys == [(1.0, 0.0), (2.0, 2.0)]


def test_undo_of_changed_keys_gives_the_old_keys():
    edits = EditLayer("Demo")
    edits.run(SetKeys("ball", "position.y", ((0.0, 1.0),)))
    inverse = edits.run(SetKeys("ball", "position.y", ((0.0, 5.0),)))
    edits.run(inverse)
    prepared = demo()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "ball", "position.y", 2.0) == pytest.approx(1.0)


def test_remove_curve_and_its_undo():
    edits = layer()
    inverse = edits.run(RemoveCurve("ball", "position.y"))
    prepared = demo()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "ball", "position.y", 1.5) == pytest.approx(0.0)
    edits.run(inverse)
    prepared = demo()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "ball", "position.y", 1.5) == pytest.approx(1.0)


def test_named_node_survives_insert_and_sidecar_round_trip(tmp_path):
    layer().save(tmp_path)
    assert (tmp_path / "edits" / "Demo.json").exists()
    edits = EditLayer.load(tmp_path, "Demo")
    for extra in (False, True):
        prepared = demo(extra)
        assert apply_edit_layer(prepared, edits) == []
        assert value(prepared, "ball", "position.y", 1.5) == pytest.approx(1.0)


def test_missing_sidecar_is_an_empty_layer(tmp_path):
    assert EditLayer.load(tmp_path, "Demo").curves == []


def test_relative_offset_adds_to_code():
    prepared = demo()
    apply_edit_layer(prepared, layer())
    assert value(prepared, "Square#0", "position.x", 2.0) == pytest.approx(1.0)  # code shift kept
    assert value(prepared, "Square#0", "position.y", 2.0) == pytest.approx(1.0)  # edit offset


def test_relative_curve_goes_after_later_absolute_code():
    class Later(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.wait(1)
            self.play(square.animate.move_to(UP), run_time=1)  # ABSOLUTE code after the curve starts
            self.wait(1)

    edits = EditLayer("Later")
    edits.run(SetKeys("Square#0", "position.y", ((0.0, 0.5),), Change.RELATIVE))
    prepared = Later().prepare()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "Square#0", "position.y", 2.5) == pytest.approx(1.5)


def test_absolute_curve_is_overridden_by_later_code():
    class Later(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.wait(1)
            self.play(square.animate.move_to(UP), run_time=1)
            self.wait(1)

    edits = EditLayer("Later")
    edits.run(SetKeys("Square#0", "position.y", ((0.0, -2.0),)))
    prepared = Later().prepare()
    apply_edit_layer(prepared, edits)
    assert value(prepared, "Square#0", "position.y", 0.5) == pytest.approx(-2.0)
    assert value(prepared, "Square#0", "position.y", 2.5) == pytest.approx(1.0)


def test_camera_keys():
    prepared = demo(True)
    apply_edit_layer(prepared, layer())
    prepared.evaluate(2.0)
    assert float(prepared.camera.position.x.value) == pytest.approx(1.5)


def test_core_plan_agrees():
    """state_at (the core) gives the same values as evaluate."""
    prepared = demo(True)
    apply_edit_layer(prepared, layer())
    ball = node_keys(prepared)["ball"].uid

    def walk(n):
        yield n
        yield from (m for c in getattr(n, "children", ()) for m in walk(c))

    for t, expected in ((1.5, 1.0), (3.0, 2.0)):
        (node,) = [n for n in walk(prepared.state_at(t)) if n.uid == ball]
        assert node.transform.position[1] == pytest.approx(expected)
    assert prepared.frame_at(2.0)[0].camera.transform.position[0] == pytest.approx(1.5)


def test_orphans_when_the_node_goes_away():
    edits = layer()
    prepared = demo(ball=False)
    orphans = apply_edit_layer(prepared, edits)
    assert [(c.node, c.field) for c in orphans] == [("ball", "position.y")]
    assert [(c.node, c.field) for c in edits.curves][0] == ("ball", "position.y")  # kept, never dropped
    assert apply_edit_layer(demo(), edits) == []  # the node is back: the curve lands again


def test_unknown_field_is_an_orphan():
    edits = EditLayer("Demo")
    edits.run(SetKeys("ball", "no_such_field", ((0.0, 1.0),)))
    assert len(apply_edit_layer(demo(), edits)) == 1


def test_field_computed_from_others_is_an_orphan():
    """A DerivedSignal (``points``, a followed position) cannot take keys."""
    edits = EditLayer("Demo")
    edits.run(SetKeys("ball", "points", ((0.0, 1.0), (1.0, 2.0))))
    prepared = demo()
    assert len(apply_edit_layer(prepared, edits)) == 1
    prepared.evaluate(0.5)


def test_unnamed_index_key_shifts_on_same_class_insert():
    """The known weakness of index keys: an inserted Square takes Square#0."""
    prepared = demo(True)
    apply_edit_layer(prepared, layer())
    assert value(prepared, "Square#1", "position.y", 2.0) == pytest.approx(0.0)


def test_named_flag():
    assert Circle(name="ball").named
    assert not Circle().named


def test_fragment_after_hand_set_keys_keeps_orders_unique_and_sorted():
    """Hand-set keys take orders between the code's; a fragment inserted
    later moves orders up and must keep every one unique, every track in
    order and every hand-set curve in the scene."""
    from manimx.animation.edit_layer import EditedKeys
    from manimx.animation.runner import Input, SceneRunner, VirtualClock
    from manimx.userland.rate_functions import linear

    class Demo(Scene):
        def construct(self):
            square = Square(name="sq")
            self.add(square, Circle(name="ball"))
            self.play(square.animate.shift(RIGHT), run_time=1)
            self.play(square.animate.shift(UP), run_time=1)
            self.wait(3)
            self.on("go", lambda value: self.play(square.animate.shift(RIGHT), run_time=0.5, rate=linear))

    runner = SceneRunner(Demo(), VirtualClock())
    edits = EditLayer("Demo")
    edits.run(SetKeys("sq", "position.x", ((0.5, 0.0), (1.5, 2.0))))
    edits.run(SetKeys("sq", "position.y", ((0.2, 0.0), (0.4, 1.0))))
    assert apply_edit_layer(runner.prepared, edits) == []
    runner.advance(to=1.2 - 1e-6)
    runner.send(Input("go"))
    runner.advance(to=1.5)
    prepared = runner.prepared
    orders = [placement.order for placement in prepared.placements]
    assert len(set(orders)) == len(orders)
    assert sum(isinstance(p.animation, EditedKeys) for p in prepared.placements) == 2
    for track in prepared.tracks:
        track_orders = [entry.placement.order for entry in track.entries]
        assert track_orders == sorted(track_orders)
    prepared.evaluate(1.3)
