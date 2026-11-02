"""ScenePlan build and state_at cost for N Squares, each with a shift.

Two shapes of scene:
  together: all N added, then one play() shifting all of them (1 placement).
  staggered: N one-square plays, each adding its square (N placements),
             the shape a live game's appends would leave behind.
"""

from __future__ import annotations

import sys
import time

from manimx.animation import Scene
from manimx.animation.plan import ScenePlan
from manimx.userland import RIGHT, Square


def together(n: int) -> type[Scene]:
    class Together(Scene):
        def construct(self) -> None:
            squares = [Square(side_length=0.1).shift(RIGHT * (i % 50) * 0.1) for i in range(n)]
            self.add(*squares)
            self.play(*(s.animate.shift(RIGHT) for s in squares), run_time=1.0)

    return Together


def staggered(n: int) -> type[Scene]:
    class Staggered(Scene):
        def construct(self) -> None:
            for i in range(n):
                square = Square(side_length=0.1)
                self.add(square)
                self.play(square.animate.shift(RIGHT), run_time=0.01)

    return Staggered


def timed(fn, repeat: int = 1) -> float:
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) / repeat * 1000


def main() -> None:
    for make in (together, staggered):
        for n in (10, 1000, 10000):
            t0 = time.perf_counter()
            prepared = make(n)().prepare()
            prepare_ms = (time.perf_counter() - t0) * 1000
            plan_ms = timed(lambda: ScenePlan(prepared))
            plan = ScenePlan(prepared)
            d = prepared.duration
            plan.state_at(0.0)
            # moving: every frame in the animated span
            frames = [d * k / 60 for k in range(1, 61)]
            moving = timed(lambda: [plan.state_at(t) for t in frames]) / len(frames)
            still = timed(lambda: [plan.state_at(d + 1.0) for _ in range(20)]) / 20
            print(
                f"{make.__name__:9} n={n:6}  prepare {prepare_ms:9.1f} ms  ScenePlan {plan_ms:9.1f} ms  "
                f"state_at moving {moving:8.3f} ms  still {still:7.3f} ms  slots {plan.evaluator.slot_count}",
                flush=True,
            )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
