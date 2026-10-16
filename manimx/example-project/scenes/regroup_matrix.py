"""RegroupMatrix: one 8x8 grid of squares, grouped again and again.

The grid turns a quarter. Its top and bottom halves become groups and
move apart, then its left and right halves, then a 2x2 window slides
over the four blocks (2x2 windows tile each 4x4 block) and turns each
one half a turn. Every regroup keeps the
squares where they are; the grid still holds them all, so the last move
of the grid carries every square.
"""

from __future__ import annotations

import math

import numpy as np

from manimx.animation import Group, Scene
from manimx.animation.nodes.group import world_matrix
from manimx.userland import DOWN, LEFT, RIGHT, UP, FadeIn, Rotate, Square
from manimx.utils.color import ManimColor

SIZE = 8
HALF = SIZE // 2


class RegroupMatrix(Scene):
    def construct(self) -> None:
        corners = (ManimColor("#58C4DD"), ManimColor("#83C167"), ManimColor("#FC6255"), ManimColor("#F0AC5F"))
        squares = []
        for row in range(SIZE):
            line = []
            for col in range(SIZE):
                u, v = col / (SIZE - 1), row / (SIZE - 1)
                top = corners[0].interpolate(corners[1], u)
                bottom = corners[2].interpolate(corners[3], u)
                color = top.interpolate(bottom, v)
                square = Square(0.32, fill_color=color, fill_opacity=1.0, stroke_width=0.0)
                line.append(square.move_to((0.4 * (col - (SIZE - 1) / 2), 0.4 * ((SIZE - 1) / 2 - row), 0.0)))
            squares.append(line)
        grid = Group(*(square for line in squares for square in line))
        self.play(FadeIn(grid), run_time=0.8)
        self.play(grid.animate.rotate(math.pi / 2), run_time=1.2)

        top = Group(*(s for line in squares[:HALF] for s in line))
        bottom = Group(*(s for line in squares[HALF:] for s in line))
        self.play(top.animate.shift(UP * 0.5), bottom.animate.shift(DOWN * 0.5))

        left = Group(*(line[c] for line in squares for c in range(HALF)))
        right = Group(*(line[c] for line in squares for c in range(HALF, SIZE)))
        self.play(left.animate.shift(LEFT * 0.5), right.animate.shift(RIGHT * 0.5))

        for row in range(0, SIZE, 2):
            for col in range(0, SIZE, 2):
                block = [squares[r][c] for r in (row, row + 1) for c in (col, col + 1)]
                center = np.mean([world_matrix(s)[:3, 3] for s in block], axis=0)
                self.play(Rotate(Group(*block, pivot=center), math.pi), run_time=0.25)

        self.play(grid.animate.rotate(-math.pi / 2).shift(RIGHT * 2), run_time=1.5)
        self.wait(0.5)
