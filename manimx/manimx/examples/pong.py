"""Pong for one: a live part (``Scene.play_live``) played with the keys.

Play it on its own: ``manimx present manimx.examples.pong:Pong``
It is also a slide of ``manimx.examples.slide_deck:Deck``.

Hold A and D to move the paddle. The ball bounces off the walls and the
paddle; each hit lights a pip. Five hits win, a miss loses; either way
the ball stops and a banner shows, green for a win, red for a loss.
R starts a new round. The game ends only on the input ``"pong:end"``.

Decisions:

* **A and D, not the arrow keys, steer**, because the views use the
  arrows to step through slides.
* **The round restarts inside the game**, not by a new live part: going
  back to the slide shows it where it was left (a slide keeps its Log),
  so R is how the presenter plays it again.
* **R resets while held, the round starts on release**, so a reset is
  one press however long the key stays down.
"""

from __future__ import annotations

from manimx.animation import Scene, Simulation
from manimx.userland import Dot, Rectangle, Square

GOAL = 5
PADDLE_Y = -3.0
PADDLE_HALF = 0.8
PADDLE_SPEED = 6.0
WALL_X = 6.0
ROOF_Y = 3.0
SERVE = (3.0, 4.0)


class Rally(Simulation):
    """The ball, the paddle, the pips and the banners, stepped once per tick."""

    def __init__(self) -> None:
        super().__init__(self.advance, until=lambda: False)  # ends on "pong:end" only
        self.ball = Dot(name="ball", radius=0.15)
        self.paddle = Rectangle(name="paddle", width=2 * PADDLE_HALF, height=0.2, fill_opacity=1.0)
        self.pips = [Dot(name=f"pip{i}") for i in range(GOAL)]
        self.won = Square(name="won", side_length=1.5, fill_opacity=1.0, color="#3c3")
        self.lost_banner = Square(name="lost", side_length=1.5, fill_opacity=1.0, color="#d33")
        self.velocity = list(SERVE)
        self.score = 0
        self.lost = False

    def nodes(self) -> list:
        return [self.ball, self.paddle, *self.pips, self.won, self.lost_banner]

    def place(self) -> None:
        """The start of a round (before the game, and again on R)."""
        self.ball.move_to((0.0, 0.0, 0.0))
        self.paddle.move_to((0.0, PADDLE_Y, 0.0))
        for i, pip in enumerate(self.pips):
            pip.move_to((-0.8 + 0.4 * i, 3.5, 0.0))
            pip.set_alpha(0.2)
        self.won.set_alpha(0.0)
        self.lost_banner.set_alpha(0.0)

    def restart(self) -> None:
        self.ball.position.x.set(0.0)
        self.ball.position.y.set(0.0)
        self.paddle.position.x.set(0.0)
        for pip in self.pips:
            pip.alpha.set(0.2)
        self.won.alpha.set(0.0)
        self.lost_banner.alpha.set(0.0)
        self.velocity = list(SERVE)
        self.score = 0
        self.lost = False

    def advance(self, dt: float) -> None:
        if "r" in self.held:
            self.restart()
            return
        if self.over():
            return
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
        if self.score >= GOAL:
            self.won.alpha.set(1.0)
        elif self.lost:
            self.lost_banner.alpha.set(1.0)

    def over(self) -> bool:
        """The round is decided (the ball waits for R)."""
        return self.lost or self.score >= GOAL


class Pong(Scene):
    """Pong for one. Hold A and D to move the paddle; five hits win; R plays again."""

    def construct(self) -> None:
        self.game = game = Rally()
        self.paddle = game.paddle
        self.add(*game.nodes())
        game.place()
        self.wait(0.5)
        self.play_live(game, name="pong")
