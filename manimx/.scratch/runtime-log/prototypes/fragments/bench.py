"""Timings for the fragments prototype (python bench.py)."""

import time

from runner import ReactiveScene, SceneRunner

from manimx.userland import RIGHT, UP, Square
from manimx.userland.rate_functions import linear


def scene_of(count: int, static_after: bool):
    class Many(ReactiveScene):
        def construct(self):
            squares = [Square(name=f"sq{i}", side_length=0.1) for i in range(count)]
            self.add(*squares)
            self.play(*[s.animate.shift(RIGHT) for s in squares], run_time=1)
            self.wait(1)
            if static_after:
                self.play(*[s.animate.shift(UP) for s in squares], run_time=1)
            self.on("go", lambda value: self.play(squares[0].animate.shift(UP * 0.1), run_time=0.2, rate=linear))

    return Many()


def fragment_cost(count: int, incremental: bool, static_after: bool, repeats: int = 20) -> tuple[float, float]:
    runner = SceneRunner(scene_of(count, static_after), incremental=incremental)
    runner.prepared.state_at(0.5)  # plan built before the fragments
    append, state = [], []
    for i in range(repeats):
        at = 0.3 + i * 0.05  # inside the first segment: static placements follow
        runner.input("go", at)
        start = time.perf_counter()
        runner.advance_to(at)
        middle = time.perf_counter()
        runner.prepared.state_at(at)
        end = time.perf_counter()
        append.append(middle - start)
        state.append(end - middle)
    return 1000 * sum(append) / repeats, 1000 * sum(state) / repeats


def game_scene(movers: int, count: int):
    class Game(ReactiveScene):
        def construct(self):
            squares = [Square(name=f"sq{i}", side_length=0.1) for i in range(count)]
            self.add(*squares)
            self.wait(0.1)

            def tick(index, inputs):
                for s in squares[:movers]:
                    s.shift(RIGHT * 0.01)

            self.every_tick(tick)

    return Game()


def tick_cost(count: int, ticks: int = 600) -> list[tuple[int, float, float]]:
    runner = SceneRunner(game_scene(50, count), tick_rate=60)
    runner.prepared.state_at(0.0)
    rows = []
    window_tick, window_state = [], []
    for k in range(ticks):
        t = k / 60
        start = time.perf_counter()
        runner.advance_to(t)
        middle = time.perf_counter()
        runner.prepared.state_at(runner.clip.compiled_time(t) or 0.0)
        end = time.perf_counter()
        window_tick.append(middle - start)
        window_state.append(end - middle)
        if (k + 1) % 120 == 0:
            rows.append((k + 1, 1000 * sum(window_tick) / 120, 1000 * sum(window_state) / 120))
            window_tick, window_state = [], []
    return rows


if __name__ == "__main__":
    for count in (10, 5000):
        for static_after in (False, True):
            for incremental in (True, False):
                append, state = fragment_cost(count, incremental, static_after)
                print(f"nodes={count:5d} static_after={static_after!s:5} {'incremental' if incremental else 'rebuild    '}: "
                      f"append {append:8.3f} ms, next state_at {state:8.3f} ms")
    for count in (10, 5000):
        for ticks, tick_ms, state_ms in tick_cost(count):
            print(f"game nodes={count:5d} 50 signals/tick, ticks up to {ticks:4d}: tick {tick_ms:7.3f} ms, state_at {state_ms:7.3f} ms")
