"""OpenCubes: Sol LeWitt's incomplete open cubes, rendered with Cycles.

After "Exploration & Epiphany" (Paul Dancstep, 3Blue1Brown): a white
open cube of square bars stands on a tiled floor and turns slowly; its
edges disappear one by one until an incomplete cube is left. Three more
appear beside it, each turned another way. Lifted and turned back, all
four turn out to be the same cube: lookalikes.

Every cube is a Group of twelve possible bars with its pivot at the
cube's center, so turning a cube turns it in place.
"""

from __future__ import annotations

import math

from manimx.animation import Backend, DirectionalLight, Group, Scene, Shape3D
from manimx.userland import FadeIn, FadeOut, Rotate
from manimx.userland.geometry import box_mesh
from manimx.userland.rate_functions import linear

SIDE = 1.6
BAR = 0.1
LIFT = SIDE / 2 + BAR / 2
"""Height of a cube's center when it stands on the floor."""
BAR_COLOR = "#f2efe9"

# Edge index: axis * 4 + corner, the corner giving the signs of the two
# other coordinates (bit 0: the first, bit 1: the second, cyclic order).
KEPT = (0, 4, 8, 9, 2)
"""The incomplete cube: five bars, connected, spanning all three axes."""
TURNS = (((0.0, 0.0, 1.0), math.pi / 2), ((1.0, 0.0, 0.0), math.pi), ((0.0, 1.0, 0.0), -math.pi / 2))
"""How each lookalike is turned (axis, angle) before it is turned back."""


def bar(index: int, center: tuple[float, float, float]) -> Shape3D:
    """Edge ``index`` of a cube centered at ``center``, as a square bar."""
    axis, corner = divmod(index, 4)
    size = [BAR, BAR, BAR]
    size[axis] = SIDE + BAR  # long enough to fill the corners
    place = list(center)
    for bit, other in enumerate(((axis + 1) % 3, (axis + 2) % 3)):
        place[other] += (SIDE / 2) * (1 if corner >> bit & 1 else -1)
    return Shape3D(box_mesh(*size), color=BAR_COLOR, roughness=0.4).move_to(tuple(place))


def cube(edges: tuple[int, ...], center: tuple[float, float, float]) -> tuple[Group, dict[int, Shape3D]]:
    bars = {index: bar(index, center) for index in edges}
    return Group(*bars.values(), pivot=center), bars


def room() -> list[Shape3D]:
    """The tiled floor, its grout lines and the back wall."""
    parts = [
        Shape3D(box_mesh(40.0, 40.0, 0.02), color="#8c7b6a", roughness=0.55).move_to((0.0, 0.0, -0.01)),
        Shape3D(box_mesh(40.0, 0.2, 12.0), color="#6f5a4b", roughness=0.9).move_to((0.0, 9.0, 6.0)),
    ]
    tile = 1.5
    for k in range(-10, 11):
        offset = (k + 0.5) * tile
        parts.append(Shape3D(box_mesh(40.0, 0.025, 0.004), color="#d9d0c4", roughness=0.7).move_to((0.0, offset, 0.0)))
        parts.append(Shape3D(box_mesh(0.025, 40.0, 0.004), color="#d9d0c4", roughness=0.7).move_to((offset, 0.0, 0.0)))
    return parts


class OpenCubes(Scene):
    backend = Backend.CYCLES

    def construct(self) -> None:
        self.camera.move_to((2.2, -5.6, 2.4)).look_at((0.0, 0.0, LIFT))
        self.camera.set_field_of_view(0.7)
        sun = DirectionalLight(direction=(0.45, 0.75, -1.0), intensity=2.6, size=0.06, color="#fff1df")
        self.add(*room(), sun)

        first, bars = cube(tuple(range(12)), (0.0, 0.0, LIFT))
        self.play(FadeIn(first), run_time=1.0)
        turning = self.start(Rotate(first, -math.pi / 2, axis=(0.0, 0.0, 1.0), rate=linear))
        for index in (index for index in range(12) if index not in KEPT):
            self.play(FadeOut(bars[index]), run_time=0.4)
        self.stop(turning)

        # Out to the left of a row of four; the camera pulls back to see it.
        places = [(-3.9 + 2.6 * k, 0.0, LIFT) for k in range(4)]
        self.play(
            first.animate.move_to(places[0]),
            self.camera.animate.move_to((0.0, -9.2, 3.4)).look_at((0.0, 0.0, LIFT)),
            run_time=1.6,
        )
        lookalikes = []
        for place, (axis, angle) in zip(places[1:], TURNS, strict=True):
            copy, _ = cube(KEPT, place)
            copy.rotate(-math.pi / 2, (0.0, 0.0, 1.0))  # as the first one ended
            copy.rotate(angle, axis)
            lookalikes.append((copy, axis, angle))
        self.play(*(FadeIn(copy) for copy, _, _ in lookalikes), lag_ratio=0.3, run_time=1.5)
        self.wait(0.5)

        # Turned back, each is the first cube again.
        for copy, axis, angle in lookalikes:
            self.play(copy.animate.shift((0.0, 0.0, 0.7)), run_time=0.5)
            self.play(Rotate(copy, -angle, axis=axis), run_time=1.0)
            self.play(copy.animate.shift((0.0, 0.0, -0.7)), run_time=0.5)
        self.wait(1.0)
