"""Cost of a removal against scene size (ticket 23).

A live scene of N squares; a handler removes the middle one. Times the
frame after the removal on a renderer that drew the frame before (the
world changes in place) against the first frame of a new renderer (the
whole scene sent, what a Reset costs at least). Best of 5.

    uv run python .scratch/live-runtime/bench_remove.py
"""

from __future__ import annotations

import time

from manimx.animation import Scene
from manimx.animation.runner import Input, SceneRunner, VirtualClock
from manimx.drivers import CoreFramePipeline
from manimx.renderer import RenderConfig
from manimx.userland import RIGHT, UP, Square

CONFIG = RenderConfig(pixel_width=320, pixel_height=180)


def scene(n: int) -> Scene:
    class Many(Scene):
        def construct(self) -> None:
            squares = [Square(side_length=0.05).shift(RIGHT * (i % 100) * 0.1 + UP * (i // 100) * 0.1) for i in range(n)]
            self.add(*squares)
            self.wait(100)
            self.on("drop", lambda value: (self.remove(squares.pop(len(squares) // 2)), self.wait(0.1)))

    return Many()


def main() -> None:
    for n in (1000, 10000):
        runner = SceneRunner(scene(n), VirtualClock())
        pipeline = CoreFramePipeline((), CONFIG, 1)
        t = 1.0
        runner.advance(to=t)
        pipeline.render(runner.live_view(), runner.now)
        live, fresh = [], []
        for _ in range(5):
            t += 0.5
            runner.advance(to=t - 1e-6)
            runner.send(Input("drop"))
            runner.advance(to=t)
            view = runner.live_view()
            start = time.perf_counter()
            pipeline.render(view, runner.now)
            live.append((time.perf_counter() - start) * 1000)
            other = CoreFramePipeline((), CONFIG, 1)
            start = time.perf_counter()
            other.render(view, runner.now)
            fresh.append((time.perf_counter() - start) * 1000)
        print(f"n={n:6}  removal in place {min(live):8.2f} ms  whole scene {min(fresh):8.2f} ms", flush=True)


if __name__ == "__main__":
    main()
