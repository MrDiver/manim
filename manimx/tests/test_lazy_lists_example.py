"""The lazy lists deck: every slide runs, offline and live, and its
buttons make the lists give their next elements."""

from __future__ import annotations

from manimx.animation.presentation import PresentationRunner, offline_timeline
from manimx.examples.lazy_lists import LazyLists


def test_the_deck_renders_offline() -> None:
    timeline = offline_timeline(LazyLists)
    assert [clip.name for clip in timeline.clips] == ["Title", "Zeros", "Naturals", "Fibonacci", "Laziness", "Summary"]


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
        runner.advance(runner.now + 2.0)


def test_each_press_computes_the_next_fibonacci_number() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Fibonacci")
    _press(runner, "next", 5)
    assert runner.runner().scene.values == [0, 1, 1, 2, 3, 5, 8]


def test_asking_forces_the_elements_one_by_one() -> None:
    runner = PresentationRunner(LazyLists)
    _to(runner, "Laziness")
    _press(runner, "ask", 3)
    assert runner.runner().scene.forced == 3
