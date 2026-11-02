"""A paddle (keys left/right) and a bouncing ball; a row of pips counts hits.

The game ends when the ball falls past the paddle, at ``goal`` hits, or on
the input "end"."""

from __future__ import annotations

from runner import GameScene, LiveSimulation

from manimx.userland import DOWN, LEFT, RIGHT, UP, Dot, Square

PADDLE_Y = -3.0
PADDLE_HALF = 0.8
PADDLE_SPEED = 6.0


class PaddleGame(LiveSimulation):
    def __init__(self, goal: int = 5, keyframe_rate: float | None = None, extra: int = 0) -> None:
        super().__init__(self.advance, dt=1 / 60, until=self.over, keyframe_rate=keyframe_rate)
        self.goal = goal
        self.ball = Dot(name="ball")
        self.paddle = Square(name="paddle", side_length=0.3)
        self.pips = [Dot(name=f"pip{i}") for i in range(goal)]
        self.extra = [Square(name=f"still{i}", side_length=0.1) for i in range(extra)]
        self.velocity = [2.3, 3.1]
        self.score = 0
        self.lost = False

    def nodes_to_add(self):
        return [self.ball, self.paddle, *self.pips, *self.extra]

    def setup(self, scene) -> None:
        """Static placement (in construct): the pips start hidden."""
        self.ball.move_to((0.0, 0.0, 0.0))
        self.paddle.move_to((0.0, PADDLE_Y, 0.0))
        for i, pip in enumerate(self.pips):
            pip.move_to((-3.0 + 0.4 * i, 3.5, 0.0))
            pip.set_alpha(0.2)

    def advance(self, dt: float) -> None:
        px = self.paddle.position.x.value
        direction = ("right" in self.held) - ("left" in self.held)
        if direction:
            self.paddle.position.x.set(max(-4.0, min(4.0, px + direction * PADDLE_SPEED * dt)))
        x = self.ball.position.x.value + self.velocity[0] * dt
        y = self.ball.position.y.value + self.velocity[1] * dt
        if abs(x) > 4.0:
            self.velocity[0] = -self.velocity[0]
            x = max(-4.0, min(4.0, x))
        if y > 3.0:
            self.velocity[1] = -abs(self.velocity[1])
        if y < PADDLE_Y + 0.2 and self.velocity[1] < 0:
            if abs(x - self.paddle.position.x.value) <= PADDLE_HALF:
                self.velocity[1] = abs(self.velocity[1])
                if self.score < len(self.pips):
                    self.pips[self.score].alpha.set(1.0)
                self.score += 1
            elif y < PADDLE_Y - 0.5:
                self.lost = True
        self.ball.position.x.set(x)
        self.ball.position.y.set(y)

    def over(self) -> bool:
        return self.lost or self.score >= self.goal


def standalone(game: PaddleGame) -> GameScene:
    class Standalone(GameScene):
        def construct(self):
            self.add(*game.nodes_to_add())
            game.setup(self)
            self.play_live(game)

    return Standalone()


def slide(game: PaddleGame) -> GameScene:
    """Static intro, next_click, the game, then a static outro."""

    class Slide(GameScene):
        def construct(self):
            title = Square(name="title", side_length=1.0)
            self.add(title, *game.nodes_to_add())
            game.setup(self)
            self.play(title.animate.shift(UP * 2), run_time=1)
            self.next_click()
            self.play_live(game)
            self.play(game.ball.animate.shift(RIGHT), title.animate.shift(DOWN), run_time=1)
            self.play(game.paddle.animate.shift(LEFT), run_time=1)

    return Slide()
