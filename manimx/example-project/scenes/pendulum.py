"""Pendulum: a double pendulum built from nested groups, taken apart and
put back together.

``arm2`` hangs at the end of ``arm1`` and turns about that point (its
pivot); turning ``arm1`` carries ``arm2`` along. Then the four parts are
taken out of the pendulum into a row at the top of the scene, keeping
where they are, laid out side by side, and ``Restore`` flies them back
into their arms, where the chain swings on.
"""

from __future__ import annotations

from manimx.animation import Group, Scene
from manimx.userland import Dot, FadeIn, Line, Restore, Rotate

GOLD, TEAL, RED = "#F0AC5F", "#58C4DD", "#FC6255"


class Pendulum(Scene):
    def construct(self) -> None:
        hook = Dot(0.06, fill_color="#ece6e2").move_to((0.0, 2.0, 0.0))
        # Rods drawn about their own centers, so laying them out moves their middles.
        rod1 = Line((0.0, 1.1, 0.0), (0.0, -1.1, 0.0), stroke_color=TEAL, stroke_width=6.0).move_to((0.0, 0.9, 0.0))
        bob1 = Dot(0.18, fill_color=GOLD).move_to((0.0, -0.2, 0.0))
        rod2 = Line((0.0, 0.85, 0.0), (0.0, -0.85, 0.0), stroke_color=TEAL, stroke_width=6.0).move_to((0.0, -1.05, 0.0))
        bob2 = Dot(0.18, fill_color=RED).move_to((0.0, -1.9, 0.0))
        arm2 = Group(rod2, bob2, pivot=(0.0, -0.2, 0.0))  # hangs at bob1
        arm1 = Group(rod1, bob1, arm2, pivot=(0.0, 2.0, 0.0))  # hangs at the hook
        self.add(hook)
        self.play(FadeIn(arm1), run_time=0.6)

        swings = [(0.7, -1.1), (-1.2, 1.6), (0.9, -1.4), (-0.4, 0.9)]
        for first, second in swings:
            self.play(Rotate(arm1, first), Rotate(arm2, second), run_time=0.9)

        parts = [rod1, bob1, rod2, bob2]
        row = Group()
        self.add(row)
        row.add(*parts)  # out of the pendulum, kept where they are
        self.play(
            *(part.animate.move_to((1.6 * index - 2.4, -2.8, 0.0)).set_rotation(1.5708) for index, part in enumerate(parts)),
            run_time=1.5,
        )
        self.wait(0.4)
        self.play(Restore(arm1), Restore(arm2), run_time=1.5)

        for first, second in [(0.6, -1.3), (-0.6, 2.1)]:
            self.play(Rotate(arm1, first), Rotate(arm2, second), run_time=0.9)
        self.wait(0.5)
