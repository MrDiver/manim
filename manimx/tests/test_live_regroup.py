"""Removals and regroups on a live SceneRunner (ticket 23): the world
sends them as changes in place (``remove``, ``set``), never the whole
scene again, and every frame equals one made from scratch."""

import numpy as np

from manimx import _core
from manimx.animation import Group, Scene
from manimx.animation.plan import ScenePlan
from manimx.animation.runner import Input, SceneRunner, VirtualClock
from manimx.drivers import CoreFramePipeline
from manimx.renderer import RenderConfig
from manimx.userland import LEFT, RIGHT, UP, Square
from manimx.userland.rate_functions import linear

CONFIG = RenderConfig(pixel_width=160, pixel_height=90)


class Board(Scene):
    """Two rows of overlapping squares in two groups, a lone square
    between them; handlers take things away and move them around."""

    def construct(self):
        colors = ["#FC6255", "#58C4DD", "#83C167", "#FFFF00"]
        self.left = Group(*(Square(side_length=1.2, color=c, fill_opacity=1.0).shift(LEFT * 2 + RIGHT * 0.5 * i) for i, c in enumerate(colors)))
        self.lone = Square(side_length=1.0, color="#FFFFFF", fill_opacity=1.0).shift(UP * 2)
        self.right = Group(*(Square(side_length=1.2, color=c, fill_opacity=0.7).shift(RIGHT * 1.5 + RIGHT * 0.5 * i + UP * 0.3 * i) for i, c in enumerate(colors)))
        self.add(self.left, self.lone, self.right)
        self.play(self.left.animate.shift(UP * 0.5), run_time=1.0, rate=linear)
        self.wait(20)
        self.on("drop", lambda value: (self.remove(self.lone), self.play(self.right.animate.shift(LEFT * 0.2), run_time=0.5)))
        self.on("regroup", lambda value: (self.right.add(self.left.children[1]), self.play(self.right.animate.shift(UP * 0.3), run_time=0.5)))
        self.on("take_out", lambda value: (self.add(self.right.children[0]), self.play(self.left.animate.shift(LEFT * 0.3), run_time=0.5)))


def test_removals_and_regroups_change_the_world_in_place():
    runner = SceneRunner(Board(), VirtualClock())
    resolver = _core.Resolver()
    live = CoreFramePipeline((), CONFIG, 1)
    kinds = []
    t = 0.0
    for name in [None, "drop", "regroup", "take_out", "regroup"]:
        t += 1.5
        if name is not None:
            runner.advance(to=t - 1e-6)
            runner.send(Input(name))
        for step in (0.0, 0.25, 0.6):
            runner.advance(to=t + step)
            _, _, changes = resolver.sync(runner.live_frame())
            kinds += [change[0] for change in changes]
            image = live.render(runner.live_view(), runner.now)
            fresh = CoreFramePipeline((), CONFIG, 1).render(_view_from_scratch(runner), runner.now)
            assert np.array_equal(image, fresh), (name, step)
    assert kinds[0] == "reset"
    assert "reset" not in kinds[1:], kinds
    assert "remove" in kinds


def _view_from_scratch(runner):
    """The live view made by a new plan of the scene compiled so far."""
    index, compiled = runner._compiled_at(runner.now)
    return ScenePlan(runner.prepared).frame_at(min(compiled, runner.prepared.segments[index].end))
