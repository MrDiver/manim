"""Widgets (spec "Widgets"): Slider, Button and Toggle own a value
RootSignal; ``Input("widget:<name>", v)`` sets it at "now". Tested at the
SceneRunner and at the port (pointer hit-testing)."""

from __future__ import annotations

import pytest

from manimx.animation import Scene
from manimx.animation.presentation import Presentation
from manimx.animation.runner import Input, SceneRunner, VirtualClock
from manimx.animation.signals.signal import derive
from manimx.userland import RIGHT, Button, Circle, Dot, Slider, Toggle
from manimx.userland.rate_functions import linear
from manimx.apps.presentation import PresentationService
from manimx.port import InProcessAdapter, NoPictures, Pointer, Port


class Lift:
    def __call__(self, value: float) -> float:
        return value - 1.0


class Panel(Scene):
    def construct(self) -> None:
        self.speed = Slider("speed", 0.0, 2.0, 1.0, width=4.0, at=(0.0, -3.0))
        self.go = Button("go", at=(4.0, -3.0))
        self.lights = Toggle("lights", at=(-4.0, -3.0))
        self.dot = Dot(radius=0.2, name="lifted")
        self.dot.position.y = derive(Lift(), self.speed.value, name="lifted.position.y")
        self.circle = Circle(radius=0.4, name="bumped")
        self.add(self.speed, self.go, self.lights, self.dot, self.circle)
        self.wait(0.5)
        self.on("widget:go", lambda v: self.play(self.circle.animate.shift(RIGHT), run_time=0.5, rate=linear))


def value_at(runner, signal, t):
    runner.prepared.plan.evaluate(t)
    return float(runner.prepared.plan.value(signal))


def test_slider_drives_a_derived_signal():
    runner = SceneRunner(Panel(), VirtualClock())
    runner.advance(to=1.0)
    runner.send(Input("widget:speed", 1.8))
    runner.advance(to=2.0)
    scene = runner.scene
    assert value_at(runner, scene.dot.position.y, 0.9) == pytest.approx(0.0)
    assert value_at(runner, scene.dot.position.y, 1.1) == pytest.approx(0.8)
    assert value_at(runner, scene.speed.knob.position.x, 1.1) == pytest.approx(-2.0 + 4.0 * 0.9)


def test_button_triggers_its_handler():
    runner = SceneRunner(Panel(), VirtualClock())
    runner.advance(to=1.0)
    runner.send(Input("widget:go", 1))
    runner.advance(to=2.0)
    assert value_at(runner, runner.scene.circle.position.x, 0.9) == pytest.approx(0.0)
    assert value_at(runner, runner.scene.circle.position.x, 1.6) == pytest.approx(1.0, abs=0.05)


def test_slider_keeps_inside_its_range():
    runner = SceneRunner(Panel(), VirtualClock())
    runner.send(Input("widget:speed", 9.0))
    runner.advance(to=0.5)
    assert value_at(runner, runner.scene.speed.value, 0.4) == pytest.approx(2.0)


def test_unknown_widget_says_which_exist():
    runner = SceneRunner(Panel(), VirtualClock())
    runner.send(Input("widget:sped", 1.0))
    with pytest.raises(LookupError, match=r"no widget named 'sped'.*go, lights, speed"):
        runner.advance(to=0.5)


def test_wrong_value_is_explained():
    runner = SceneRunner(Panel(), VirtualClock())
    runner.send(Input("widget:speed", "fast"))
    with pytest.raises(ValueError, match=r"slider 'speed' needs a number"):
        runner.advance(to=0.5)


class Deck(Presentation):
    def construct(self) -> list[Scene]:
        return [Panel()]


def test_port_maps_pointer_drag_and_clicks_to_widgets():
    service = PresentationService(Deck)
    view = InProcessAdapter(Port(service, NoPictures()), draws=True)
    # Default camera: 8 units high, 16:9 -> x in [-64/9, 64/9]. Track y=-3 -> v = 0.875.
    half_width = 4.0 * 16 / 9

    def u(x):
        return 0.5 + x / (2 * half_width)

    view.send(Pointer("down", u(-2.0), 0.875))  # slider's left end
    view.send(Pointer("move", u(1.0), 0.875))  # 3/4 along: 1.5
    view.send(Pointer("up", u(1.0), 0.875))
    view.send(Pointer("down", u(-4.0), 0.875))  # the toggle
    view.send(Pointer("up", u(-4.0), 0.875))
    service.runner.advance(to=0.5)
    inputs = [(name, value) for _, name, value in service.runner.runner().inputs]
    assert inputs == [("widget:speed", 0.0), ("widget:speed", 1.5), ("widget:lights", 1.0)]
