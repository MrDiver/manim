"""The test presentation: a click slide, a widget slide, a game slide,
and a scripted session that performs it on virtual clocks."""

from __future__ import annotations

import numpy as np

from live import Input, Presentation, PresentationRunner, Scene, Slider
from manimx.animation import Simulation
from manimx.animation.audio import Sound
from manimx.animation.signals.signal import derive
from manimx.userland import DOWN, LEFT, RIGHT, UP, Circle, Dot, Square
from manimx.userland.rate_functions import linear


def sine(seconds: float, hz: float = 440.0, rate: int = 48_000) -> Sound:
    t = np.arange(round(seconds * rate)) / rate
    return Sound((0.2 * np.sin(2 * np.pi * hz * t)).astype(np.float32), rate)


class ClickSlide(Scene):
    """Two builds. Mention the beep."""

    def construct(self):
        self.square = Square(side_length=1.0, name="square")
        self.add(self.square)
        self.play_sound(sine(0.8, 660))
        self.play(self.square.animate.shift(LEFT * 2), run_time=1, rate=linear)
        self.cue("built")
        self.next_click(offline=1.0)
        self.play(self.square.animate.shift(UP), run_time=1, rate=linear)
        self.next_click(offline=1.0)
        self.play(self.square.animate.shift(RIGHT * 3), run_time=1, rate=linear)
        self.emit("clickslide:done")


class Lift:
    """dot y from the slider value (continuous reaction)."""

    def __call__(self, value: float) -> float:
        return value - 1.0


class WidgetSlide(Scene):
    """Drag the speed slider."""

    def construct(self):
        self.speed = Slider("speed", 0.0, 2.0, 1.0)
        self.dot = Dot(radius=0.2, name="lifted")
        self.dot.position.y = derive(Lift(), self.speed.value, name="lifted.position.y")
        self.circle = Circle(radius=0.4, name="bumped")
        self.circle.move_to((-3.0, 1.0, 0.0))
        self.add(self.speed, self.dot, self.circle)
        self.wait(0.5)
        self.on("widget:speed", lambda v: self.play(self.circle.animate.shift(RIGHT * 0.5), run_time=0.4, rate=linear))


class Pong(Simulation):
    """A paddle on keys left/right and a bouncing ball."""

    name = "pong"

    def __init__(self, ball, paddle, goal: int = 3) -> None:
        super().__init__(self.advance, dt=1 / 60, until=self.over, max_time=1e9)
        self.ball, self.paddle, self.goal = ball, paddle, goal
        self.velocity = [2.3, 3.1]
        self.score, self.lost = 0, False

    def advance(self, dt: float) -> None:
        held = getattr(self, "held", set())
        px = self.paddle.position.x.value
        direction = ("right" in held) - ("left" in held)
        if direction:
            self.paddle.position.x.set(max(-4.0, min(4.0, px + direction * 6.0 * dt)))
        x = self.ball.position.x.value + self.velocity[0] * dt
        y = self.ball.position.y.value + self.velocity[1] * dt
        if abs(x) > 4.0:
            self.velocity[0] = -self.velocity[0]
            x = max(-4.0, min(4.0, x))
        if y > 2.5:
            self.velocity[1] = -abs(self.velocity[1])
        if y < -2.8 and self.velocity[1] < 0:
            if abs(x - self.paddle.position.x.value) <= 0.8:
                self.velocity[1] = abs(self.velocity[1])
                self.score += 1
            elif y < -3.3:
                self.lost = True
        self.ball.position.x.set(x)
        self.ball.position.y.set(y)

    def over(self) -> bool:
        return self.lost or self.score >= self.goal


class GameSlide(Scene):
    """Play pong live; the outro depends on the end."""

    def construct(self):
        self.ball = Dot(radius=0.15, name="ball")
        self.paddle = Square(side_length=0.3, name="paddle")
        self.paddle.move_to((0.0, -3.0, 0.0))
        self.title = Square(side_length=0.5, name="title")
        self.add(self.title, self.ball, self.paddle)
        self.play(self.title.animate.shift(UP * 3), run_time=0.5, rate=linear)
        self.play_live(Pong(self.ball, self.paddle))
        self.on("pong:end", self.outro)

    def outro(self):
        self.play(self.ball.animate.set_alpha(0.2), self.title.animate.shift(DOWN), run_time=1, rate=linear)


class Talk(Presentation):
    def construct(self):
        return [ClickSlide(), WidgetSlide(), GameSlide()]


def perform(end: float = 16.0):
    """The scripted session (presentation clock, seconds)."""
    p = PresentationRunner(Talk)
    p.next(1.5)                  # click 1
    p.next(3.0)                  # click 2
    p.next(5.0)                  # -> WidgetSlide
    for t, v in ((5.5, 1.5), (6.0, 0.5), (6.5, 2.0)):
        p.send(Input("widget:speed", v), t)   # drags
    p.next(7.5)                  # -> GameSlide
    p.back(8.0)                  # back: WidgetSlide at its end
    p.next(8.5)                  # GameSlide again, continues
    t, held = 8.5, None
    game = p.slides[2]
    while t < 13.0:              # keys: steer under the ball
        t = round(t + 0.1, 6)
        p.advance(t)
        if p.runner(2).game is None and p.runner(2).part_index:
            break
        want = "right" if game.ball.position.x.value > game.paddle.position.x.value else "left"
        if want != held:
            if held:
                p.send(Input(f"key:{held}", False), t)
            p.send(Input(f"key:{want}", True), t)
            held = want
    if p.runner(2).game is not None:
        p.send(Input("pong:end"), 13.0)
    return p, p.finish(end, sine(end))
