"""A two-slide Presentation, rendered offline with ``offline_timeline``.

Run: ``python -m manimx.examples.slide_deck out.mp4``
Present: ``python -m manimx.web.present manimx.examples.slide_deck:Deck``
"""

from __future__ import annotations

import sys

from manimx.animation import Scene
from manimx.animation.presentation import Presentation, offline_timeline
from manimx.animation.signals.kinds import ROTATION
from manimx.animation.signals.signal import derive
from manimx.examples.pong import Pong
from manimx.robjects.transform import quaternion_from_axis_angle
from manimx.userland import RIGHT, UP, Button, Circle, Slider, Square
from manimx.userland.rate_functions import linear


class Hello(Scene):
    """Say hello. Click to lift the square."""

    def construct(self) -> None:
        square = Square()
        self.add(square)
        self.play(square.animate.shift(RIGHT * 2), run_time=1, rate=linear)
        self.next_click(offline=0.5)
        self.play(square.animate.shift(UP), run_time=1, rate=linear)


class Circles(Scene):
    """The circle slide."""

    def construct(self) -> None:
        circle = Circle()
        self.add(circle)
        self.play(circle.animate.shift(UP * 2), run_time=1.5, rate=linear)


class Turn:
    """The square's rotation about z from the slider's value (radians)."""

    def __call__(self, value: float):
        return quaternion_from_axis_angle((0.0, 0.0, 1.0), value)


class Knobs(Scene):
    """Drag the slider to turn the square; press the button to bump the circle."""

    def construct(self) -> None:
        self.turn = Slider("turn", 0.0, 3.14, 0.0, width=5.0, at=(0.0, -2.5))
        self.bump = Button("bump", at=(4.5, -2.5))
        self.square = Square(fill_opacity=0.5)
        self.square.position.x.set(-2.0)
        self.square.rotation = derive(Turn(), self.turn.value, kind=ROTATION, name="square.rotation")
        self.circle = Circle(radius=0.6)
        self.circle.position.x.set(2.0)
        self.add(self.turn, self.bump, self.square, self.circle)
        self.wait(0.1)
        self.on("widget:bump", lambda presses: self.play(self.circle.animate.shift(UP * 0.3), run_time=0.3, rate=linear))


class Deck(Presentation):
    def construct(self) -> list[Scene]:
        return [Hello(), Knobs(), Pong(), Circles()]


if __name__ == "__main__":
    from manimx.drivers import RenderSettings, VideoFile, render
    from manimx.renderer.config import RenderConfig

    settings = RenderSettings(config=RenderConfig(pixel_width=480, pixel_height=270), fps=30)
    render(offline_timeline(Deck), VideoFile(sys.argv[1]), settings)
