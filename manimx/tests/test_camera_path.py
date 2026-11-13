"""CameraPath: a camera that follows a path at a progress keyed by hand."""

import numpy as np
from manimx.animation import CameraPath, Scene
from manimx.playback import Timeline
from manimx.animation.edit_layer import EditLayer, SetKeys, apply_edit_layer, node_keys
from manimx.userland import Polyline


def demo(edits: EditLayer | None = None):
    class Demo(Scene):
        def construct(self):
            path = Polyline([(0.0, 0.0, 11.0), (4.0, 0.0, 11.0), (4.0, 2.0, 11.0)])
            self.add(CameraPath(path, self.camera, name="flight"))
            self.wait(4)

    prepared = Demo().prepare()
    if edits is not None:
        assert apply_edit_layer(prepared, edits) == []
    return prepared


def test_sampling_the_camera_follows_the_path_at_the_keyed_progress():
    edits = EditLayer("Demo")
    edits.run(SetKeys("flight", "progress", ((0.0, 0.0), (4.0, 1.0))))
    timeline = Timeline()
    timeline.add(demo(edits))
    at = {t: timeline.frame_at(t)[0].camera.transform.position for t in (0.0, 2.0, 3.9)}
    np.testing.assert_allclose(at[0.0], (0.0, 0.0, 11.0), atol=1e-6)
    np.testing.assert_allclose(at[2.0], (3.0, 0.0, 11.0), atol=1e-6)  # half of the length 6
    np.testing.assert_allclose(at[3.9], (4.0, 1.85, 11.0), atol=1e-6)


def test_progress_is_edited_through_set_keys_and_undone():
    edits = EditLayer("Demo")
    edits.run(SetKeys("flight", "progress", ((0.0, 0.0), (4.0, 1.0))))
    undo = edits.run(SetKeys("flight", "progress", ((0.0, 1.0),)))
    prepared = demo(edits)
    prepared.evaluate(0.0)
    np.testing.assert_allclose(prepared.camera.position.value, (4.0, 2.0, 11.0), atol=1e-6)
    edits.run(undo)
    prepared = demo(edits)
    prepared.evaluate(2.0)
    np.testing.assert_allclose(prepared.camera.position.value, (3.0, 0.0, 11.0), atol=1e-6)


def test_cameras_are_keyed_by_their_name():
    prepared = demo()
    assert node_keys(prepared)["camera"] is prepared.camera
