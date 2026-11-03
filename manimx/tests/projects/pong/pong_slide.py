"""A paddle game as a slide: intro, the game, an outro on its end.

Used by tests/test_takes.py. ``FastPong`` is the same slide after an edit
(a faster ball), against which a take of ``Pong`` no longer fits.
"""

from manimx.animation import Scene, Simulation
from manimx.userland import DOWN, RIGHT, UP, Dot, Square

PADDLE_Y = -3.0


class Paddle(Simulation):
    def __init__(self, speed: float = 1.0, goal: int = 3) -> None:
        super().__init__(self.advance, until=self.over)
        self.goal = goal
        self.ball = Dot(name="ball")
        self.paddle = Square(name="paddle", side_length=0.3)
        self.velocity = [2.3 * speed, 3.1 * speed]
        self.score = 0
        self.lost = False

    def advance(self, dt: float) -> None:
        direction = ("right" in self.held) - ("left" in self.held)
        px = max(-4.0, min(4.0, self.paddle.position.x.value + direction * 6.0 * dt))
        self.paddle.position.x.set(px)
        x = self.ball.position.x.value + self.velocity[0] * dt
        y = self.ball.position.y.value + self.velocity[1] * dt
        if abs(x) > 4.0:
            self.velocity[0] = -self.velocity[0]
            x = max(-4.0, min(4.0, x))
        if y > 3.0:
            self.velocity[1] = -abs(self.velocity[1])
        if y < PADDLE_Y + 0.2 and self.velocity[1] < 0:
            if abs(x - px) <= 0.8:
                self.velocity[1] = abs(self.velocity[1])
                self.score += 1
            elif y < PADDLE_Y - 0.5:
                self.lost = True
        self.ball.position.x.set(x)
        self.ball.position.y.set(y)

    def over(self) -> bool:
        return self.lost or self.score >= self.goal


class Pong(Scene):
    speed = 1.0

    def construct(self):
        self.game = game = Paddle(self.speed)
        self.title = Square(name="title", side_length=1.0)
        self.add(self.title, game.ball, game.paddle)
        game.paddle.move_to((0.0, PADDLE_Y, 0.0))
        self.play(self.title.animate.shift(UP * 2), run_time=1)
        self.play_live(game)
        self.on("paddle:end", self.outro)

    def outro(self, _):
        self.play(self.game.ball.animate.shift(RIGHT), self.title.animate.shift(DOWN), run_time=1)


class FastPong(Pong):
    speed = 1.5
