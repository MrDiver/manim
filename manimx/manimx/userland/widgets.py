"""Slider, Button and Toggle: widgets the audience drags and clicks.

Each is a :class:`~manimx.animation.nodes.widget.Widget` built from
ordinary shapes, so it draws and animates like any node. Positions are in
world units; ``at`` is the widget's center.

    speed = Slider("speed", 0, 2, 1)
    dot.position.y = derive(Lift(), speed.value)   # follows the drag
    self.on("widget:go", lambda presses: ...)      # Button("go")
"""

from __future__ import annotations

from typing import Any

from ..animation.nodes.widget import Widget
from ..animation.signals.signal import derive
from .lines import Line
from .shapes2d import Dot, RoundedRectangle


class KnobX:
    """Knob x from a value in ``[minimum, maximum]`` (a class, not a lambda:
    readable state)."""

    def __init__(self, left: float, width: float, minimum: float, maximum: float) -> None:
        self.left, self.width, self.minimum, self.maximum = left, width, minimum, maximum

    def __call__(self, value: float) -> float:
        return self.left + self.width * (value - self.minimum) / (self.maximum - self.minimum)


class BoxWidget(Widget):
    """A widget hit inside an axis-aligned box: ``center`` and the half
    width and height (``half``), set from the widget's own geometry."""

    center: tuple[float, float]
    half: tuple[float, float]

    def hit(self, x: float, y: float) -> bool:
        return abs(x - self.center[0]) <= self.half[0] and abs(y - self.center[1]) <= self.half[1]


SLIDER_PAD = 0.3
"""How far around a slider's track a press still grabs it."""

TOGGLE_SIZE = (1.0, 0.5)


class Slider(BoxWidget):
    """A track with a knob; ``value`` runs from ``minimum`` to ``maximum``.
    Values outside are kept at the nearest end."""

    kind = "slider"

    def __init__(self, name: str, minimum: float, maximum: float, value: float, width: float = 3.0, at: tuple[float, float] = (0.0, -3.0)) -> None:
        if not maximum > minimum:
            raise ValueError(f"The slider '{name}' needs a maximum larger than its minimum (got {minimum} to {maximum}).")
        self.left, self.y, self.width = at[0] - width / 2, at[1], width
        self.center, self.half = at, (width / 2 + SLIDER_PAD, SLIDER_PAD)
        self.track = Line((self.left, at[1], 0.0), (self.left + width, at[1], 0.0), name=f"{name}.track")
        self.knob = Dot(radius=0.15, name=f"{name}.knob")
        self.knob.position.y.set(at[1])
        self.minimum, self.maximum = float(minimum), float(maximum)
        super().__init__(self.track, self.knob, name=name, value=self.checked_range(name, value))
        self.knob.position.x = derive(KnobX(self.left, width, self.minimum, self.maximum), self.value, name=f"{name}.knob.x")

    def checked_range(self, name: str, value: float) -> float:
        return min(max(float(value), float(self.minimum)), float(self.maximum))

    def checked(self, value: Any) -> float:
        return self.checked_range(self.name, super().checked(value))

    def pointer(self, action: str, x: float, y: float, current: float) -> float | None:
        return self.checked(self.minimum + (x - self.left) / self.width * (self.maximum - self.minimum))


class Button(BoxWidget):
    """A box to click; ``value`` counts the presses."""

    kind = "button"

    def __init__(self, name: str, width: float = 1.2, height: float = 0.6, at: tuple[float, float] = (0.0, -3.0)) -> None:
        self.center, self.half = at, (width / 2, height / 2)
        self.box = RoundedRectangle(width, height, corner_radius=0.15, name=f"{name}.box", fill_opacity=0.3)
        self.box.move_to((at[0], at[1], 0.0))
        super().__init__(self.box, name=name, value=0)

    def pointer(self, action: str, x: float, y: float, current: float) -> float | None:
        return current + 1 if action == "down" else None


class Toggle(BoxWidget):
    """A switch; ``value`` is 0 (off) or 1 (on)."""

    kind = "toggle"

    def __init__(self, name: str, on: bool = False, at: tuple[float, float] = (0.0, -3.0)) -> None:
        width, height = TOGGLE_SIZE
        self.center, self.half = at, (width / 2, height / 2)
        self.box = RoundedRectangle(width, height, corner_radius=height / 2, name=f"{name}.box")
        self.box.move_to((at[0], at[1], 0.0))
        self.knob = Dot(radius=0.18, name=f"{name}.knob")
        self.knob.position.y.set(at[1])
        super().__init__(self.box, self.knob, name=name, value=float(on))
        self.knob.position.x = derive(KnobX(at[0] - width / 4, width / 2, 0.0, 1.0), self.value, name=f"{name}.knob.x")

    def checked(self, value: Any) -> float:
        if value in (0, 1):  # True and False too
            return float(value)
        raise ValueError(f"The toggle '{self.name}' is on or off: send 1 or 0 (or true or false), not {value!r}.")

    def pointer(self, action: str, x: float, y: float, current: float) -> float | None:
        return 1.0 - current if action == "down" else None
