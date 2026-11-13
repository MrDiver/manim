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
from manimx.apps.presentation import PresentationService, load_presentation
from manimx.port import InProcessAdapter, Next, NoPictures, Port
from manimx.port import Input as PortInput

CONFIG = RenderConfig(pixel_width=64, pixel_height=36)


def test_the_game_ends_only_on_its_end_event() -> None:
    scene = Pong()
    runner = SceneRunner(scene)
    runner.advance(8.0)  # nobody steers: the ball is missed, the game goes on
    assert runner.live_game is not None
    runner.send(Input("pong:end"))
    runner.advance(8.1)
    assert runner.live_game is None


def test_a_miss_stops_the_ball_and_r_plays_again() -> None:
    scene = Pong()
    runner = SceneRunner(scene)
    game = scene.game
    runner.advance(8.0)
    assert game.lost_banner.alpha.value == 1.0
    stopped = game.ball.position.y.value
    runner.advance(9.0)
    assert game.ball.position.y.value == stopped
    runner.send(Input("key:r", True))
    runner.advance(9.5)
    assert (game.ball.position.x.value, game.ball.position.y.value) == (0.0, 0.0)
    assert game.lost_banner.alpha.value == 0.0
    runner.send(Input("key:r", False))
    runner.advance(10.0)
    assert game.ball.position.y.value > 0.0  # served again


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


def _port(presentation, clock: VirtualClock) -> tuple[Port, PresentationService]:
    service = PresentationService(presentation, clock=clock, config=CONFIG)
    port = Port(service, NoPictures())
    InProcessAdapter(port, draws=True)
    return port, service


def _play(port: Port, service: PresentationService, clock: VirtualClock, scene: Pong) -> None:
    """Hold d for half a second, then end the game."""
    x = scene.paddle.position.x.value
    port.receive(PortInput("key:d", True))
    clock.time += 0.5
    port.tick()
    port.receive(PortInput("key:d", False))
    assert scene.paddle.position.x.value > x + 1.0
    port.receive(PortInput("pong:end"))
    clock.time += 3.0
    port.tick()
    assert service.runner.runner().live_game is None


def test_a_single_scene_runs_standalone_on_the_port() -> None:
    clock = VirtualClock()
    port, service = _port(load_presentation("manimx.examples.pong:Pong"), clock)
    clock.time += 1.0  # past the half-second before the game
    port.tick()
    _play(port, service, clock, service.runner.slides[0])


def test_the_game_is_a_slide_of_the_example_deck() -> None:
    clock = VirtualClock()
    port, service = _port(Deck, clock)
    k = service.runner.names.index("Pong")
    while service.runner.current < k:
        port.receive(Next())
        clock.time += 2.0
        port.tick()
    _play(port, service, clock, service.runner.slides[k])


def test_back_during_the_game_starts_it_again_and_once_more_leaves() -> None:
    from manimx.animation.presentation import Presentation, PresentationRunner
    from manimx.examples.slide_deck import Deck

    class TwoSlides(Presentation):
        def construct(self):  # the slide before Pong, then Pong
            slides = Deck().slides()
            k = [type(s).__name__ for s in slides].index("Pong")
            return slides[k - 1 : k + 1]

    runner = PresentationRunner(TwoSlides)
    while runner.current == 0:
        runner.advance(runner.now + 5.0)
        runner.next()
    runner.advance(runner.now + 8.0)  # the game runs; the ball is missed
    assert runner.runner().scene.game.lost
    runner.back()
    assert runner.current == 1
    runner.advance(runner.now + 0.1)
    game = runner.runner().scene.game
    assert runner.runner().live_game is not None and not game.lost
    assert (game.ball.position.y.value) == pytest.approx(0.0, abs=0.5)  # served again
    runner.back()
    assert runner.current == 0
