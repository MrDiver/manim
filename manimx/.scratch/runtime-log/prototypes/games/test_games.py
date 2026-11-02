"""Games as live Simulations (run: pytest --no-cov in this folder)."""

import numpy as np
import pytest
from paddle import PaddleGame, slide, standalone
from runner import GAME_END, GameRunner


def autopilot(runner: GameRunner, game: PaddleGame, until: float) -> None:
    """Steer the paddle under the ball with key inputs, tick by tick."""
    held = None
    t = runner.now
    while runner.game is not None and t < until:
        want = "right" if game.ball.position.x.value > game.paddle.position.x.value + 0.1 else "left"
        if want != held:
            if held:
                runner.input(f"up:{held}", t)
            runner.input(f"down:{want}", t)
            held = want
        t = runner.game_start_global + (runner.tick + 1) * game.dt
        runner.advance_to(t)


def max_scrub_error(runner: GameRunner, keys) -> float:
    error = 0.0
    for compiled, values in runner.shown:
        for key in keys:
            error = max(error, abs(float(runner.value_at(compiled, key)) - float(values[key])))
    return error


def run_standalone(keyframe_rate=None, chunk_ticks=30):
    game = PaddleGame(keyframe_rate=keyframe_rate)
    runner = GameRunner(standalone(game), chunk_ticks=chunk_ticks)
    runner.keep_shown = True
    autopilot(runner, game, until=30.0)
    return game, runner


def test_scrubbing_matches_what_was_shown_live() -> None:
    game, runner = run_standalone()
    assert runner.game is None and game.score == game.goal  # ended by its goal
    keys = [s.id for s in (*game.ball.position.axes[:2], game.paddle.position.x, *(p.alpha for p in game.pips))]
    assert max_scrub_error(runner, keys) < 1e-9  # keyframes on every tick: exact
    assert runner.timeline.event_times()[GAME_END] == pytest.approx(game.time)


def test_fewer_keyframes_interpolate_between() -> None:
    game, runner = run_standalone(keyframe_rate=20)
    keys = [s.id for s in (*game.ball.position.axes[:2], game.paddle.position.x)]
    error = max_scrub_error(runner, keys)
    print("max interpolation error at 20 keyframes/s:", error)
    assert error < 0.2  # corners (bounces, key changes) between keyframes: <= speed * interval


def test_replaying_inputs_gives_identical_chunks() -> None:
    game, runner = run_standalone()
    again = PaddleGame()
    replayed = GameRunner(standalone(again))
    replayed.replay(runner.recorded, ticks=10**6)
    assert len(runner.chunks) == len(replayed.chunks) > 3
    for a, b in zip(runner.chunks, replayed.chunks, strict=True):
        assert np.array_equal(a.times, b.times)
        assert [s.name for s, _ in a._keyframes.values()] == [s.name for s, _ in b._keyframes.values()]
        for (_, va), (_, vb) in zip(a._keyframes.values(), b._keyframes.values(), strict=True):
            assert np.array_equal(np.asarray(va, dtype=float), np.asarray(vb, dtype=float))


def test_live_frame_equals_the_log_at_now() -> None:
    game = PaddleGame()
    runner = GameRunner(standalone(game))
    runner.input("down:right", 0.2)
    runner.advance_to(1.0)  # chunk boundary at 30 ticks: everything is in the Log
    live = runner.live_frame()
    assert repr(live) == repr(runner.state_at(runner.offset + game.time))


def test_game_as_a_slide_with_static_intro_and_outro() -> None:
    game = PaddleGame()
    runner = GameRunner(slide(game))
    runner.advance_to(1.5)
    assert runner.game is None  # holding for the click
    runner.input("click", 2.0)
    runner.input("down:left", 2.5)
    runner.input("end", 3.0)
    runner.advance_to(10.0)
    assert runner.game is None and game.score == 0 and not game.lost
    assert game.time == pytest.approx(1.0)  # the end tick runs no step
    final_x = game.ball.position.x.value
    prepared = runner.prepared
    outro = prepared.segments[2]
    plan = prepared.plan
    plan.evaluate(outro.offset + 1.0)
    assert plan.value(game.ball.position.x) == pytest.approx(final_x + 1.0)  # outro continues from the game
    plan.evaluate(outro.offset + 2.0)
    paddle_end = plan.value(game.paddle.position.x)
    plan.evaluate(prepared.segments[1].end)
    assert paddle_end == pytest.approx(plan.value(game.paddle.position.x) - 1.0)
    # the whole Timeline plays: global 3.0 is the game's end, 4.0 one second into the outro
    assert runner.timeline.event_times() == {"click:0": 2.0, GAME_END: pytest.approx(3.0)}
    assert runner.clip.compiled_time(4.0) == pytest.approx(outro.offset + 1.0)
