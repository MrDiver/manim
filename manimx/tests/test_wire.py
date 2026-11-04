"""A live slide's Updates as bytes, tick by tick (``Resolver.encode``):
the stream the port sends a browser (ticket 03). The first tick sends
the scene whole; later ticks of a moving shape cost a few hundred bytes."""

from manimx import _core
from manimx.animation import Scene
from manimx.animation.runner import SceneRunner, VirtualClock
from manimx.userland import RIGHT, Circle
from manimx.userland.rate_functions import linear


class Moving(Scene):
    def construct(self):
        self.dot = Circle(radius=0.5, fill_opacity=1.0)
        self.add(self.dot)
        self.play(self.dot.animate.shift(RIGHT * 3), run_time=2.0, rate=linear)
        self.wait(5)


def test_a_live_slide_gives_its_encoded_updates_each_tick():
    runner = SceneRunner(Moving(), VirtualClock())
    resolver = _core.Resolver()
    sizes = []
    for tick in range(1, 31):
        runner.advance(to=tick / 30)
        message = resolver.encode(runner.live_frame())
        assert isinstance(message, bytes)
        sizes.append(len(message))
    assert sizes[0] > 600, sizes  # the circle's points, fill and stroke
    assert max(sizes[1:]) < 300, sizes
