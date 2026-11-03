"""Player and Excursion: play a recorded Performance, pause and explore."""

from __future__ import annotations

import numpy as np

from manimx.animation.player import Player
from manimx.animation.runner import Input, SceneRunner, VirtualClock

from test_performance_timeline import _talk
from test_presentation import Talk


def _values(group) -> list[list[float]]:
    return [np.round(np.asarray(child.transform.matrix(), dtype=float), 6).tolist() for child in group.children]


def _shown(views) -> list:
    return [_values(view.root) for view in views]


def test_pausing_forks_the_slide_as_it_was_recorded() -> None:
    _, performance = _talk()
    player = Player(performance)
    t = 1.75  # Intro, after the space input at 1.5
    excursion = player.pause(t)
    assert _shown(excursion.view()) == _shown(player.timeline.frame_at(t))
    assert excursion.slide == 0


def test_an_excursion_reacts_but_never_reaches_the_performance() -> None:
    _, performance = _talk()
    inputs = [list(s) if s else s for s in performance.slide_inputs]
    events = list(performance.events)
    player = Player(performance)
    before = _shown(player.timeline.frame_at(1.75))
    excursion = player.pause(1.75)
    excursion.input("key:space", 3.0)
    excursion.advance(1.0)
    assert _shown(excursion.view()) != before  # the square moved on
    assert [list(s) if s else s for s in performance.slide_inputs] == inputs
    assert performance.events == events
    assert player.resume() == 1.75
    assert player.excursion is None
    assert _shown(player.frame()) == before


def test_playing_on_after_an_excursion_shows_the_recording() -> None:
    _, performance = _talk()
    reference = Player(performance)
    player = Player(performance)
    player.pause(1.75).input("key:space", 3.0)
    player.resume()
    player.play_to(4.5)
    assert player.time == 4.5
    assert _shown(player.frame()) == _shown(reference.timeline.frame_at(4.5))


def test_the_fork_is_a_fresh_runner_replaying_inputs_up_to_the_pause() -> None:
    _, performance = _talk()
    excursion = Player(performance).pause(1.75)
    expected = SceneRunner(Talk().slides()[0], VirtualClock())
    for tick, name, value in performance.slide_inputs[0] or []:
        if tick * expected.dt <= excursion.local + 1e-9:
            expected.send(Input(name, value), tick=tick)
    expected.advance(excursion.local)
    assert _values(excursion.runner.live_frame()) == _values(expected.live_frame())
