"""RegroupStacks: random picks from a grid, stacked into columns.

The 8x8 grid moves up and turns a quarter. Then, one pick at a time, a
random set of its squares leaves the grid for a new group at the top of
the scene (each square kept where it is) and flies into a vertical
stack; the stacks stand side by side in a row. At the end every stack
hops as one group, and the grid turns back with what is left in it.
Then Restore flies every square back into the grid, which turns whole.
"""

from __future__ import annotations

import math

import numpy as np

from manimx.animation import Group, Scene
from manimx.userland import UP, FadeIn, Restore, Square
from manimx.utils.color import ManimColor

SIZE = 8
PICKS = (5, 7, 4, 8, 6, 5, 7)
"""How many squares each random pick takes."""
STEP = 0.4


class RegroupStacks(Scene):
    def construct(self) -> None:
        corners = (ManimColor("#58C4DD"), ManimColor("#83C167"), ManimColor("#FC6255"), ManimColor("#F0AC5F"))
        squares = []
        for row in range(SIZE):
            for col in range(SIZE):
                u, v = col / (SIZE - 1), row / (SIZE - 1)
                color = corners[0].interpolate(corners[1], u).interpolate(corners[2].interpolate(corners[3], u), v)
                square = Square(0.32, fill_color=color, fill_opacity=1.0, stroke_width=0.0)
                squares.append(square.move_to((STEP * (col - (SIZE - 1) / 2), STEP * ((SIZE - 1) / 2 - row), 0.0)))
        grid = Group(*squares, pivot=(0.0, 0.0, 0.0))
        self.play(FadeIn(grid), run_time=0.8)
        self.play(grid.animate.shift(UP * 2.0).rotate(math.pi / 2), run_time=1.2)

        order = np.random.default_rng(7).permutation(len(squares))
        start = 0
        stacks = []
        for index, count in enumerate(PICKS):
            picked = [squares[i] for i in order[start : start + count]]
            start += count
            # A stack at the top of the scene: the squares leave the grid
            # (kept where they are), so turning the grid later leaves them.
            stack = Group()
            self.add(stack)
            stack.add(*picked)
            stacks.append(stack)
            x = 1.3 * (index - (len(PICKS) - 1) / 2)
            moves = [square.animate.move_to((x, -3.6 + STEP * level, 0.0)).set_rotation(0.0) for level, square in enumerate(picked)]
            self.play(*moves, lag_ratio=0.15, run_time=0.9)

        self.play(*(stack.animate.shift(UP * 0.6) for stack in stacks), lag_ratio=0.3, run_time=1.2)
        self.play(*(stack.animate.shift(UP * -0.6) for stack in stacks), lag_ratio=0.3, run_time=1.2)
        self.play(grid.animate.rotate(-math.pi / 2), run_time=1.5)
        # Every square flies back to its place in the grid and rejoins it,
        # so the last turn takes all 64 along again.
        self.play(Restore(grid), run_time=1.8)
        self.play(grid.animate.shift(UP * -2.0).rotate(math.pi), run_time=1.5)
        self.wait(0.5)
