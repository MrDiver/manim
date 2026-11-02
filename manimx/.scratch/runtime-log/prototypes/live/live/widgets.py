"""Widgets (design.md §3.4): nodes that own a RootSignal value.

``Slider(name, minimum, maximum, value)`` is a Group (a track Line and a
knob Dot) with a ``value`` RootSignal; the knob's x is derived from it, so
views draw the widget like any node. ``Input("widget:<name>", v)`` sets
``value`` at "now" (an instant placement: a fragment of one placement).
"""

from __future__ import annotations

from collections.abc import Iterator

from manimx.animation.nodes.group import Group
from manimx.animation.nodes.node import animatable
from manimx.animation.signals.signal import SCALAR, RootSignal, Signal, derive
from manimx.animation.signals.signal_tracks import Change
from manimx.userland import Dot, Line


class KnobX:
    """Knob x from the slider value (a class, not a lambda: readable state)."""

    def __init__(self, left: float, width: float, minimum: float, maximum: float) -> None:
        self.left, self.width, self.minimum, self.maximum = left, width, minimum, maximum

    def __call__(self, value: float) -> float:
        return self.left + self.width * (value - self.minimum) / (self.maximum - self.minimum)


class Slider(Group):
    def __init__(self, name: str, minimum: float, maximum: float, value: float, width: float = 3.0,
                 at: tuple[float, float] = (0.0, -3.0)) -> None:
        left = at[0] - width / 2
        self.track = Line((left, at[1], 0.0), (left + width, at[1], 0.0), name=f"{name}.track")
        self.knob = Dot(radius=0.12, name=f"{name}.knob")
        self.knob.position.y.set(at[1])
        super().__init__(self.track, self.knob, name=name)
        self.minimum, self.maximum = float(minimum), float(maximum)
        self.value = RootSignal(float(value), SCALAR, name=f"{name}.value")
        self.knob.position.x = derive(KnobX(left, width, self.minimum, self.maximum), self.value, name=f"{name}.knob.x")

    def signals(self) -> Iterator[Signal]:
        yield from super().signals()
        yield self.value

    @animatable
    def set_value(self, value: float):
        value = min(max(float(value), self.minimum), self.maximum)
        return [(self.value, Change.ABSOLUTE, value)]
