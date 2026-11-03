"""The Pong example (ticket 13): a live game standalone in the Local app
and as a slide of the example deck. Keys reach it through the port; its
end event runs the outro either way."""

from __future__ import annotations

import pytest

from manimx.animation import SceneRunner
from manimx.animation.presentation import offline_timeline
from manimx.animation.runner import Input, VirtualClock
from manimx.examples.pong import Pong
from manimx.examples.slide_deck import Deck
from manimx.renderer.config import RenderConfig
from manimx.web import port as p
from manimx.web.present import _load

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def test_the_game_ends_on_its_end_event_and_runs_the_outro() -> None:
    scene = Pong()
    runner = SceneRunner(scene)
    runner.send(Input("pong:end"), tick=60)
    runner.advance(5.0)
    assert runner.live_game is None
    plan = runner.prepared.plan
    plan.evaluate(runner.compiled_at(5.0))
    assert plan.value(scene.banner.alpha) == 1.0


def test_the_live_view_shows_the_game_as_it_runs() -> None:
    scene = Pong()
    runner = SceneRunner(scene)
    runner.advance(2.0)
    assert runner.live_game is not None
    ball = next(n for n in runner.live_view()[0].root.children if n.uid == scene.game.ball.uid)
    assert tuple(ball.transform.position[:2]) == (scene.game.ball.position.x.value, scene.game.ball.position.y.value)
    assert ball.transform.position[1] != 0.0


def test_the_deck_with_the_game_still_renders_offline() -> None:
    timeline = offline_timeline(Deck)
    assert [clip.name for clip in timeline.clips] == ["Hello", "Knobs", "Pong", "Circles"]
    pong = timeline.clips[2]
    assert pong.end - pong.start == pytest.approx(0.5)  # the game holds 0 s offline


def _play(port: p.PresentationPort, clock: VirtualClock, scene: Pong) -> None:
    """Hold d for half a second, then end the game; the outro shows."""
    x = scene.paddle.position.x.value
    port.receive(p.Input("key:d", True))
    clock.time += 0.5
    port.tick()
    port.receive(p.Input("key:d", False))
    assert scene.paddle.position.x.value > x + 1.0
    port.receive(p.Input("pong:end"))
    clock.time += 3.0
    port.tick()
    runner = port.runner.runner()
    assert runner.live_game is None
    plan = runner.prepared.plan
    plan.evaluate(runner.compiled_at(runner.now))
    assert plan.value(scene.banner.alpha) == 1.0


def test_a_single_scene_runs_standalone_on_the_port() -> None:
    clock = VirtualClock()
    port = p.PresentationPort(_load("manimx.examples.pong:Pong"), clock=clock, config=CONFIG)
    clock.time += 1.0  # past the half-second before the game
    port.tick()
    _play(port, clock, port.runner.slides[0])


def test_the_game_is_a_slide_of_the_example_deck() -> None:
    clock = VirtualClock()
    port = p.PresentationPort(Deck, clock=clock, config=CONFIG)
    k = port.runner.names.index("Pong")
    while port.runner.current < k:
        port.receive(p.Next())
        clock.time += 2.0
        port.tick()
    _play(port, clock, port.runner.slides[k])
