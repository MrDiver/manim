"""Widget: a Group that owns a value ``RootSignal`` (spec "Widgets").

``Input("widget:<name>", v)`` sent to a SceneRunner sets the widget's
``value`` at "now" as a fragment of one placement. Continuous reactions
are ``DerivedSignal``s of ``value``; discrete reactions are handlers,
``scene.on("widget:<name>", fn)``, run after the value is set.

The concrete widgets (Slider, Button, Toggle) live in
``manimx.userland.widgets``; the core knows only this interface, which
the runner (inputs) and the port (pointer hit-testing) use.

Decisions:

* **Inputs carry the new value**, never "flip" or "press": the port
  reads the current value and sends the result, so a recorded input list
  replays to the same scene without knowing any widget's state.
* **Hit-testing uses the layout the widget was built with** (world
  units, ``hit``). A widget that is moved by animation is not followed
  yet.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..signals.signal import SCALAR, RootSignal, Signal
from ..signals.signal_tracks import Change
from .group import Group
from .node import Node, animatable


class Widget(Group):
    """A Group with a number ``value`` the audience can change."""

    kind = "widget"
    """The plain word used in messages ("slider", "button", ...)."""

    def __init__(self, *children: Node, name: str, value: float) -> None:
        super().__init__(*children, name=name)
        self.value = RootSignal(float(value), SCALAR, name=f"{name}.value")

    def signals(self) -> Iterator[Signal]:
        yield from super().signals()
        yield self.value

    def checked(self, value: Any) -> float:
        """``value`` as this widget stores it; ValueError in plain words."""
        if isinstance(value, bool):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"The {self.kind} '{self.name}' needs a number, but got {value!r}.") from None

    @animatable
    def set_value(self, value: Any):
        return [(self.value, Change.ABSOLUTE, self.checked(value))]

    def hit(self, x: float, y: float) -> bool:
        """Whether world point (x, y) is on the widget."""
        raise NotImplementedError

    def pointer(self, action: str, x: float, y: float, current: float) -> float | None:
        """The new value for a pointer ``action`` ("down", "move", "up") at
        world (x, y) after the widget was grabbed; None: no change."""
        raise NotImplementedError
