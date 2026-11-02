"""Per-tick cost of a live game over time (python bench.py)."""

import time

from paddle import PaddleGame, standalone
from runner import GameRunner


def bench(extra: int, last: int = 6000) -> None:
    game = PaddleGame(goal=5, extra=extra)
    game.until = lambda: False  # never ends
    runner = GameRunner(standalone(game))
    windows = {60: [], 600: [], 6000: []}
    frames = {60: [], 600: [], 6000: []}
    held = None
    for tick in range(1, last + 1):
        t = tick * game.dt
        want = "right" if game.ball.position.x.value > game.paddle.position.x.value else "left"
        if want != held:
            if held:
                runner.input(f"up:{held}", t)
            runner.input(f"down:{want}", t)
            held = want
        start = time.perf_counter()
        runner.advance_to(t)
        middle = time.perf_counter()
        runner.live_frame()
        end = time.perf_counter()
        for at in windows:
            if at - 30 < tick <= at + 30:  # 60 ticks: two chunk appends included
                windows[at].append(middle - start)
                frames[at].append(end - middle)
    for at in windows:
        print(f"nodes={extra + 7:5d} tick {at:5d}: tick {1000 * sum(windows[at]) / 60:.3f} ms "
              f"(chunks amortized), live frame {1000 * sum(frames[at]) / 60:.3f} ms")
    start = time.perf_counter()
    runner.sync_plan()
    middle = time.perf_counter()
    runner.prepared.state_at(runner.offset + game.time / 2)
    end = time.perf_counter()
    print(f"nodes={extra + 7:5d} scrub after {last} ticks: plan sync {1000 * (middle - start):.2f} ms, "
          f"state_at {1000 * (end - middle):.3f} ms; chunks {len(runner.chunks)}")


if __name__ == "__main__":
    bench(3)
    bench(993)
