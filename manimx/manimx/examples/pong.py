"""Pong for one: a live part (``Scene.play_live``) played with the keys.

Play it on its own: ``python -m manimx.web.present manimx.examples.pong:Pong``
It is also a slide of ``manimx.examples.slide_deck:Deck``.

Hold A and D to move the paddle. The ball bounces off the walls and the
paddle; each hit lights a pip. Five hits win, a miss loses; either way
(or the input ``"pong:end"``) the game ends and the outro shows a banner,
green for a win, red for a loss.

Decision: A and D, not the arrow keys, steer, because the views use the
arrows to step through slides.
"""

from __future__ import annotations

from manimx.animation import Scene, Simulation
from manimx.userland import UP, Dot, Rectangle, Square
from manimx.userland.animations import FadeIn
from manimx.userland.rate_functions import linear

GOAL = 5
PADDLE_Y = -3.0
PADDLE_HALF = 0.8
PADDLE_SPEED = 6.0
WALL_X = 6.0
ROOF_Y = 3.0


class Rally(Simulation):
    """The ball, the paddle and the pips, stepped once per tick."""

    def __init__(self) -> None:
        super().__init__(self.advance, until=self.over)
        self.ball = Dot(name="ball", radius=0.15)
        self.paddle = Rectangle(name="paddle", width=2 * PADDLE_HALF, height=0.2, fill_opacity=1.0)
        self.pips = [Dot(name=f"pip{i}") for i in range(GOAL)]
        self.velocity = [3.0, 4.0]
        self.score = 0
        self.lost = False

    def nodes(self) -> list:
        return [self.ball, self.paddle, *self.pips]

    def place(self) -> None:
        self.ball.move_to((0.0, 0.0, 0.0))
        self.paddle.move_to((0.0, PADDLE_Y, 0.0))
        for i, pip in enumerate(self.pips):
            pip.move_to((-0.8 + 0.4 * i, 3.5, 0.0))
            pip.set_alpha(0.2)

    def advance(self, dt: float) -> None:
        paddle_x = self.paddle.position.x
        direction = ("d" in self.held) - ("a" in self.held)
        if direction:
            limit = WALL_X - PADDLE_HALF
            paddle_x.set(max(-limit, min(limit, paddle_x.value + direction * PADDLE_SPEED * dt)))
        x = self.ball.position.x.value + self.velocity[0] * dt
        y = self.ball.position.y.value + self.velocity[1] * dt
        if abs(x) > WALL_X:
            self.velocity[0] = -self.velocity[0]
            x = max(-WALL_X, min(WALL_X, x))
        if y > ROOF_Y:
            self.velocity[1] = -abs(self.velocity[1])
        if y < PADDLE_Y + 0.25 and self.velocity[1] < 0:
            if abs(x - paddle_x.value) <= PADDLE_HALF:
                self.velocity[1] = abs(self.velocity[1])
                self.pips[min(self.score, GOAL - 1)].alpha.set(1.0)
                self.score += 1
            elif y < PADDLE_Y - 0.5:
                self.lost = True
        self.ball.position.x.set(x)
        self.ball.position.y.set(y)

    def over(self) -> bool:
        return self.lost or self.score >= GOAL


class Pong(Scene):
    """Pong for one. Hold A and D to move the paddle; five hits win."""

    def construct(self) -> None:
        self.game = game = Rally()
        self.paddle = game.paddle
        self.banner = Square(name="banner", side_length=1.5, fill_opacity=1.0)
        self.banner.set_alpha(0.0)
        self.add(*game.nodes(), self.banner)
        game.place()
        self.wait(0.5)
        self.play_live(game, name="pong")
        self.on("pong:end", self.outro)

    def outro(self, _value: object) -> None:
        self.banner.set_fill("#3c3" if self.game.score >= GOAL else "#d33")
        self.play(FadeIn(self.banner, shift=UP, run_time=0.8, rate=linear))
