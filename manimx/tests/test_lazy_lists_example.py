"""The lazy lists deck: every slide runs, offline and live, and its
buttons evaluate the lists one step at a time."""

from __future__ import annotations

from manimx.animation.presentation import PresentationRunner, offline_timeline
from manimx.examples.lazy_lists import LazyLists


def test_the_deck_renders_offline() -> None:
    timeline = offline_timeline(LazyLists)
    assert [clip.name for clip in timeline.clips] == ["Title", "Zeros", "Naturals", "Fibonacci", "Memory", "Summary"]


def _to(runner: PresentationRunner, name: str) -> None:
    while runner.names[runner.current] != name:
        runner.next()
        runner.advance(runner.now + 5.0)


def _press(runner: PresentationRunner, button: str, times: int) -> None:
    """Release the slide's clicks, then press ``button``."""
    for _ in range(4):
        runner.advance(runner.now + 5.0)
        holds = sum(1 for segment in runner.runner().prepared.segments if segment.offline is not None)
        if runner._nexts_sent >= holds:
            break
        runner.next()
    runner.advance(runner.now + 5.0)
    for presses in range(1, times + 1):
        runner.input(f"widget:{button}", presses)
        runner.advance(runner.now + 3.0)


def test_each_press_computes_the_next_fibonacci_number() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Fibonacci")
    _press(runner, "next", 5)
    assert runner.runner().scene.values == [0, 1, 1, 2, 3, 5, 8]


def test_forcing_fib_in_memory_costs_one_addition_each() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Memory")
    _press(runner, "force", 3)
    assert runner.runner().scene.values == [0, 1, 1, 2, 3]
    assert runner.runner().scene.forced == 3


def test_forcing_nats_and_stepping_zero() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Zeros")
    _press(runner, "step", 5)
    assert runner.runner().scene.steps == 5
    _to(runner, "Naturals")
    _press(runner, "force", 4)
    assert runner.runner().scene.values == [0, 1, 2, 3, 4]


def test_back_takes_one_force_away() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Memory")
    _press(runner, "force", 2)
    runner.back()
    assert runner.runner().scene.values == [0, 1, 1]
