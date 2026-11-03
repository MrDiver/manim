"""Fragment cost against scene size (tickets 09, 10).

A scene of N squares, each shifted once; a handler shifts one square or
adds a new one, or puts a new one into the group holding them all. Times one fragment (input to plan ready, then one
state_at) on the appending path, and a full plan rebuild for comparison.

    uv run python .scratch/live-runtime/bench_append.py
"""

from __future__ import annotations

import time

from manimx.animation import Group, Scene
from manimx.animation.plan import ScenePlan
from manimx.animation.runner import Input, SceneRunner, VirtualClock
from manimx.userland import RIGHT, UP, Square


def scene(n: int) -> Scene:
    class Many(Scene):
        def construct(self) -> None:
            squares = [Square(side_length=0.1) for _ in range(n)]
            group = Group(*squares)
            self.add(group)
            self.play(*(s.animate.shift(RIGHT) for s in squares), run_time=1.0)
            self.wait(10)
            self.on("move", lambda value: self.play(squares[0].animate.shift(UP), run_time=0.5))
            self.on("join", lambda value: (group.add(Square(side_length=0.1)), self.play(squares[0].animate.shift(UP), run_time=0.5)))
            self.on("make", lambda value: self.play(Square(side_length=0.1).animate.shift(UP), run_time=0.5))

    return Many()


def fragment_ms(runner: SceneRunner, name: str, at: float) -> float:
    runner.advance(to=at)
    runner.send(Input(name))
    start = time.perf_counter()
    count = len(runner.prepared.placements)
    runner.advance(to=at + 0.05)  # past the next tick, where the input runs
    runner.live_frame()
    assert len(runner.prepared.placements) > count  # the fragment ran
    return (time.perf_counter() - start) * 1000


def main() -> None:
    for n in (10, 1000, 10000):
        runner = SceneRunner(scene(n), VirtualClock())
        runner.live_frame()  # the plan exists
        move = min(fragment_ms(runner, "move", 2.0 + k) for k in range(5))
        make = min(fragment_ms(runner, "make", 8.0 + k * 0.2) for k in range(5))
        join = min(fragment_ms(runner, "join", 9.0 + k * 0.2) for k in range(5))
        start = time.perf_counter()
        runner.prepared.plan._make_graph()  # what a join cost before ticket 10
        remake = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        ScenePlan(runner.prepared)
        rebuild = (time.perf_counter() - start) * 1000
        print(f"n={n:6}  fragment move {move:8.2f} ms  fragment make {make:8.2f} ms  join {join:8.2f} ms  graph remake {remake:8.2f} ms  full rebuild {rebuild:8.1f} ms", flush=True)


if __name__ == "__main__":
    main()
