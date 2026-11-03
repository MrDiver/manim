"""Several cameras per scene, a camera per clip, cuts (design.md 3.9)."""

import time

import pytest
from manimx.animation import Scene, Timeline
from manimx.animation.nodes.camera import Camera
from manimx.userland import Circle, Square


class Stage(Scene):
    def construct(self):
        self.add(Square().shift([-2, 0, 0]), Circle().shift([2, 0, 0]))
        close = self.add_camera(Camera("close", position=(2, 0, 11), frame_height=3.0))
        self.add_camera(Camera("wide", frame_height=16.0))
        self.wait(1)
        self.play(close.animate.shift([-4, 0, 0]), run_time=2)
        self.cut_to("close")
        self.wait(1)


def x(view):
    return view.camera.transform.position[0]


def test_prepared_scene_lists_its_cameras_scene_camera_first():
    prepared = Stage().prepare()
    assert [camera.name for camera in prepared.cameras] == ["camera", "close", "wide"]
    assert prepared.cameras[0] is prepared.camera


def test_camera_names_are_unique():
    class Twice(Scene):
        def construct(self):
            self.add_camera(Camera("camera"))

    with pytest.raises(ValueError, match="camera"):
        Twice().prepare()


def test_two_clips_of_one_scene_render_from_different_cameras():
    prepared = Stage().prepare()
    timeline = Timeline()
    main = timeline.add(prepared, camera="camera")
    close = timeline.add(prepared, camera="close", layer=1)
    a, b = timeline.frame_at(2.0)
    assert a.camera.frame_height == 8.0 and x(a) == 0.0
    assert b.camera.frame_height == 3.0 and x(b) == pytest.approx(0.0)  # halfway from 2 to -2
    assert a.root.uid == main.uid and b.root.uid == close.uid
    assert [c.uid for c in a.root.children] == [c.uid for c in b.root.children]


def test_frame_at_renders_through_any_camera():
    plan = Stage().prepare().plan
    assert plan.frame_at(0.5, camera="wide").camera.frame_height == 16.0
    assert plan.frame_at(0.5).camera.frame_height == 8.0
    with pytest.raises(KeyError):
        plan.frame_at(0.5, camera="missing")


def test_clip_without_camera_follows_active_camera_cuts():
    prepared = Stage().prepare()
    timeline = Timeline()
    timeline.add(prepared)
    assert timeline.frame_at(0.5)[0].camera.frame_height == 8.0
    assert timeline.frame_at(3.5)[0].camera.frame_height == 3.0


def test_multicam_benchmark_near_prototype():
    """Prototype (2000 squares): 1 clip 1.65 ms, 2 clips 1.95, 4 clips 3.0."""

    class Big(Scene):
        def construct(self):
            squares = [Square(0.1).shift([i % 50 * 0.2 - 5, i // 50 * 0.2 - 4, 0]) for i in range(2000)]
            self.add(*squares)
            self.add_camera(Camera("close", frame_height=3.0))
            self.play(*[s.animate.rotate(1.0) for s in squares], run_time=4)

    prepared = Big().prepare()
    for clips in (1, 2, 4):
        timeline = Timeline()
        for k in range(clips):
            timeline.add(prepared, camera="close" if k % 2 else "camera", layer=k)
        timeline.frame_at(0.0)
        n = 100
        start = time.perf_counter()
        for i in range(n):
            timeline.frame_at(i / 25)
        print(f"{clips} clips: {(time.perf_counter() - start) / n * 1e3:.2f} ms/frame")
