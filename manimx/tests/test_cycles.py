"""The Cycles backend (manimx.backends.cycles): scenes with ``backend =
Backend.CYCLES`` drawn by Blender's path tracer and composited by the
core like the core's own renders. Skipped without Blender."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from manimx.animation import Backend, ClippingGroup, DirectionalLight, Scene, Shape3D
from manimx.drivers import CoreFramePipeline, FrameList, RenderSettings
from manimx.drivers import render as offline_render
from manimx.renderer import RenderConfig
from manimx.userland import FadeIn, Line, Square
from manimx.userland.geometry import box_mesh, sphere_mesh

needs_blender = pytest.mark.skipif(shutil.which("blender") is None, reason="needs Blender")
CONFIG = RenderConfig(pixel_width=160, pixel_height=90, background_color="#0d0d12")


class Room(Scene):
    """A floor, a box and a ball moving up, lit by the sun."""

    def construct(self) -> None:
        self.camera.move_to((0.0, -9.0, 5.0)).look_at((0.0, 0.0, 0.5))
        self.camera.set_field_of_view(0.8)
        floor = Shape3D(box_mesh(10.0, 10.0, 0.02), color="#d0d0d0", roughness=0.9).move_to((0.0, 0.0, -0.01))
        box = Shape3D(box_mesh(1.0, 1.0, 1.0), color="#58C4DD").move_to((-1.6, 1.2, 0.5))
        ball = Shape3D(sphere_mesh(0.8, 32, 16), color="#ffffff", roughness=0.3).move_to((1.0, 0.0, 0.8))
        self.add(floor, box, ball, DirectionalLight(direction=(-0.3, 0.5, -1.0), intensity=3.0))
        self.play(ball.animate.shift((0.0, 0.0, 1.0)), run_time=1.0)


class CyclesRoom(Room):
    backend = Backend.CYCLES


def render(scene: type[Scene], times: list[float]) -> list[np.ndarray]:
    prepared = scene().prepare()
    pipeline = CoreFramePipeline((), CONFIG, 1)
    return [pipeline.render(prepared.frame_at, t).astype(float) for t in times]


@needs_blender
def test_cycles_draws_what_the_core_draws_and_follows_the_changes() -> None:
    wgpu = render(Room, [0.0, 1.0])
    cycles = render(CyclesRoom, [0.0, 1.0])
    for core_frame, cycles_frame in zip(wgpu, cycles, strict=True):
        # The background is the compositor's in both.
        np.testing.assert_allclose(cycles_frame[2, 2], core_frame[2, 2], atol=2)
        # The same objects in the same places; Cycles adds bounced light.
        assert np.abs(cycles_frame - core_frame)[..., :3].mean() < 12
    # The ball moved up between the frames, in Cycles too.
    assert np.abs(cycles[1] - cycles[0]).max() > 100


class Flat(Scene):
    """Paths: a filled square with a stroke, an open line, moving right."""

    def construct(self) -> None:
        square = Square(2.0, fill_color="#FC6255", fill_opacity=1.0, stroke_color="#ffffff", stroke_width=8.0)
        line = Line((-3.0, -2.0, 0.0), (3.0, -2.0, 0.0), stroke_color="#83C167", stroke_width=12.0)
        self.add(square, line)
        self.play(square.animate.shift((2.0, 0.0, 0.0)), run_time=1.0)


class CyclesFlat(Flat):
    backend = Backend.CYCLES


@needs_blender
def test_cycles_draws_paths_as_the_core_does() -> None:
    wgpu = render(Flat, [0.0, 1.0])
    cycles = render(CyclesFlat, [0.0, 1.0])
    for core_frame, cycles_frame in zip(wgpu, cycles, strict=True):
        # Unlit: the fill's own color where the core puts it, tone mapped
        # with the rest of the Cycles picture (the core leaves its own
        # paths out of tone mapping), so a little darker.
        np.testing.assert_allclose(cycles_frame[45, 80], core_frame[45, 80], atol=24)
        assert np.abs(cycles_frame - core_frame)[..., :3].mean() < 6
    # The square moved right, and its points were not sent again.
    assert np.abs(cycles[1] - cycles[0]).max() > 100


class Arrivals(Scene):
    """Things added later and fading in, a mesh moving, a path moving."""

    backend = Backend.CYCLES

    def construct(self) -> None:
        self.camera.move_to((0.0, -9.0, 5.0)).look_at((0.0, 0.0, 0.5))
        self.camera.set_field_of_view(0.8)
        floor = Shape3D(box_mesh(10.0, 10.0, 0.02), color="#d0d0d0", roughness=0.9).move_to((0.0, 0.0, -0.01))
        ball = Shape3D(sphere_mesh(0.8, 32, 16), color="#ffffff", roughness=0.3).move_to((1.0, 0.0, 0.8))
        self.add(floor, ball, DirectionalLight(direction=(-0.3, 0.5, -1.0), intensity=3.0))
        self.play(ball.animate.shift((0.0, 0.0, 1.0)), run_time=0.5)
        box = Shape3D(box_mesh(1.0, 1.0, 1.0), color="#58C4DD").move_to((-1.6, 1.2, 0.5))
        square = Square(1.0, fill_color="#FC6255", fill_opacity=1.0).move_to((-2.0, -1.0, 0.02))
        self.play(FadeIn(box), square.animate.shift((1.0, 0.0, 0.0)), run_time=0.5)
        self.wait(0.25)


@needs_blender
def test_a_render_bakes_cycles_scenes_into_one_animation_showing_what_stills_show() -> None:
    times = RenderSettings(CONFIG, fps=8).frame_times(Arrivals().prepare().duration)
    stills = render(Arrivals, times)
    sink = FrameList()
    offline_render(Arrivals, sink, RenderSettings(CONFIG, fps=8))
    assert len(sink.frames) == len(stills)
    for still, baked in zip(stills, sink.frames, strict=True):
        # The same picture up to the denoiser's noise.
        assert np.abs(still - baked.astype(float))[..., :3].mean() < 3
    # Nothing shows before it is added: no box, no shadow of it.
    np.testing.assert_allclose(sink.frames[0], stills[0], atol=40)


@needs_blender
def test_cycles_refuses_what_it_cannot_draw() -> None:
    class Clipped(Scene):
        backend = Backend.CYCLES

        def construct(self) -> None:
            self.add(ClippingGroup(Square(), Square(1.0)))
            self.wait()

    with pytest.raises(NotImplementedError, match="clipping groups"):
        render(Clipped, [0.0])
