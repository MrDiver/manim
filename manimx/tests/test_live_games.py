"""Live parts: ``play_live`` games on a SceneRunner (spec "Live
Simulation", ticket 12). Ported from prototypes/games and prototypes/live.

A paddle (keys left/right) and a bouncing ball; a row of pips counts hits.
The game ends when the ball falls past the paddle, at ``goal`` hits, or on
the input ``"paddle:end"``.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from manimx.animation import Scene, Simulation
from manimx.playback import SceneRunner
from manimx.playback.runner import Input
from manimx.userland import DOWN, LEFT, RIGHT, UP, Dot, Square

PADDLE_Y = -3.0
PADDLE_HALF = 0.8
PADDLE_SPEED = 6.0


class Paddle(Simulation):
    def __init__(self, goal: int = 5, extra: int = 0) -> None:
        super().__init__(self.advance, until=self.over)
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

    def setup(self) -> None:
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


def standalone(game: Paddle) -> Scene:
    class Standalone(Scene):
        def construct(self):
            self.add(*game.nodes_to_add())
            game.setup()
            self.play_live(game)

    return Standalone()


def slide(game: Paddle) -> Scene:
    """Static intro, a click, the game, an outro handler on its end."""

    class Slide(Scene):
        def construct(self):
            self.title = Square(name="title", side_length=1.0)
            self.add(self.title, *game.nodes_to_add())
            game.setup()
            self.play(self.title.animate.shift(UP * 2), run_time=1)
            self.next_click()
            self.play_live(game)
            self.on("paddle:end", self.outro)
            self.play(game.paddle.animate.shift(LEFT), run_time=1)

        def outro(self, _):
            self.play(game.ball.animate.shift(RIGHT), self.title.animate.shift(DOWN), run_time=1)

    return Slide()


def drawn(tree) -> np.ndarray:
    """What a render object tree shows, without uids: per drawn node its
    position, scale and alpha (the paddle game moves and fades only)."""
    return np.array([[*n.transform.position, *n.transform.scale, n.alpha] for n in tree.children])


def same(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal up to rounding: a keyframe read back through its
    interpolation differs from the value set by the step in the last
    bits."""
    return a.shape == b.shape and np.allclose(a, b, rtol=0.0, atol=1e-9)


def autopilot(runner: SceneRunner, game: Paddle, until: float, shown: list | None = None) -> None:
    """Steer the paddle under the ball, tick by tick; ``shown`` collects
    (global time, live frame) per tick."""
    held = None
    runner.advance(runner.now)
    while runner.live_game is not None and runner.now < until:
        want = "right" if game.ball.position.x.value > game.paddle.position.x.value + 0.1 else "left"
        if want != held:
            if held:
                runner.send(Input(f"key:{held}", False))
            runner.send(Input(f"key:{want}", True))
            held = want
        runner.advance(runner.tick * runner.dt)
        if shown is not None and runner.live_game is not None:
            shown.append((runner.now, drawn(runner.live_frame())))


def test_a_game_runs_live_and_ends_on_its_own():
    game = Paddle()
    runner = SceneRunner(standalone(game))
    runner.advance(0.0)
    assert runner.live_game is not None
    autopilot(runner, game, until=60.0)
    assert runner.live_game is None and game.score == game.goal
    assert runner.prepared.segments[0].duration == pytest.approx(game.time, abs=1e-9)


def test_scrubbing_a_recorded_game_matches_the_live_frames():
    game = Paddle()
    runner = SceneRunner(standalone(game))
    shown: list = []
    autopilot(runner, game, until=60.0, shown=shown)
    assert len(shown) > 300
    prepared = runner.prepared
    for g, frame in shown[::7]:
        assert same(drawn(prepared.state_at(runner.compiled_at(g))), frame)


def test_live_frame_equals_the_log_at_now_mid_game():
    game = Paddle()
    runner = SceneRunner(standalone(game))
    runner.send(Input("key:right", True), tick=12)
    runner.advance(1.3)
    assert runner.live_game is not None
    assert same(drawn(runner.live_frame()), drawn(runner.prepared.state_at(runner.compiled_at(runner.now))))


def test_replaying_the_inputs_rebuilds_the_same_game():
    game = Paddle()
    runner = SceneRunner(standalone(game))
    autopilot(runner, game, until=60.0)
    again = Paddle()
    replayed = SceneRunner(standalone(again))
    for tick, name, value in runner.inputs:
        replayed.send(Input(name, value), tick)
    replayed.advance(runner.now)
    assert replayed.live_game is None and again.time == game.time and again.score == game.score
    a, b = runner.prepared, replayed.prepared
    times = np.linspace(0.0, a.duration, 97)
    assert all(np.array_equal(drawn(a.state_at(t)), drawn(b.state_at(t))) for t in times)  # bit for bit


def test_game_as_a_slide_with_intro_end_input_and_outro_handler():
    game = Paddle()
    scene = slide(game)
    runner = SceneRunner(scene)
    runner.advance(1.5)
    assert runner.live_game is None  # holding for the click
    runner.send(Input("next"), tick=120)
    runner.send(Input("key:left", True), tick=150)
    runner.send(Input("paddle:end"), tick=180)
    runner.advance(10.0)
    assert runner.live_game is None and game.score == 0 and not game.lost
    assert game.time == pytest.approx(59 / 60)  # started on tick 120, the end tick runs no step
    final_x = game.ball.position.x.value
    prepared = runner.prepared
    plan = prepared.plan
    # the handler's outro starts at the end input and continues from the game
    plan.evaluate(runner.compiled_at(4.0))
    assert plan.value(game.ball.position.x) == pytest.approx(final_x + 1.0)
    # static code after play_live runs after the hold, from the final state too
    end_x = plan.value(game.paddle.position.x)
    plan.evaluate(prepared.segments[1].end)
    assert end_x == pytest.approx(plan.value(game.paddle.position.x) - 1.0)


def test_static_animation_still_running_at_play_live_is_an_error():
    class Overlap(Scene):
        def construct(self):
            game = Paddle()
            self.add(*game.nodes_to_add())
            self.start(game.ball.animate.shift(UP), run_time=2)
            self.wait(1)
            self.play_live(game)

    with pytest.raises(ValueError, match="play_live"):
        SceneRunner(Overlap())


def test_per_tick_cost_stays_flat_over_a_long_game():
    game = Paddle(extra=3)
    game.until = lambda: False  # never ends
    runner = SceneRunner(standalone(game))
    windows: dict[int, float] = {}
    for at in (60, 600, 6000):
        while runner.tick < at - 30:
            runner.advance(runner.tick * runner.dt)
        ticks = []
        while runner.tick < at + 30:  # 60 ticks: two chunk appends included
            start = time.perf_counter()
            runner.advance(runner.tick * runner.dt)
            runner.live_frame()
            ticks.append(time.perf_counter() - start)
        windows[at] = sorted(ticks)[len(ticks) // 2]  # the median: a GC pause is not the game's cost
    print({at: f"{1000 * cost:.3f} ms" for at, cost in windows.items()})
    assert windows[6000] < 2 * windows[600] + 1e-4
