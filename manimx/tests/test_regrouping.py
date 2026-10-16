"""Regrouping: a node moves between groups while a scene is composed,
keeping where it is in the world (manimx/animation/nodes/group.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from manimx.animation import Group, PreparedScene, Scene
from manimx.robjects import RGroup, RNode
from manimx.userland import DOWN, LEFT, RIGHT, UP, Dot, Line, Restore, Rotate, Square

SIZE = 10


def world_positions(scene: PreparedScene, t: float) -> dict[int, np.ndarray]:
    """The world position of every leaf drawn at ``t``, by uid."""
    found: dict[int, np.ndarray] = {}

    def walk(node: RNode, matrix: np.ndarray) -> None:
        matrix = matrix @ node.transform.matrix()
        if isinstance(node, RGroup):
            for child in node.children:
                walk(child, matrix)
        else:
            assert node.uid not in found, "a node is drawn in two places"
            found[node.uid] = matrix[:3, 3].copy()

    walk(scene.state_at(t), np.eye(4))
    return found


def turn(angle: float, point: np.ndarray, about: np.ndarray = np.zeros(3)) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = point - about
    return about + np.array([c * x - s * y, s * x + c * y, z])


class Matrix(Scene):
    """10x10 squares: the grid turns a quarter, its top and bottom halves
    move apart, then its left and right halves, then a 2x2 window slides
    over the blocks and turns each one half a turn."""

    def construct(self) -> None:
        self.squares = [[Square(0.8).move_to((col - 4.5, 4.5 - row, 0.0)) for col in range(SIZE)] for row in range(SIZE)]
        self.grid = Group(*(square for row in self.squares for square in row))
        self.add(self.grid)
        self.play(self.grid.animate.rotate(math.pi / 2))  # t 0..1
        top = Group(*(s for row in self.squares[:5] for s in row))
        bottom = Group(*(s for row in self.squares[5:] for s in row))
        self.play(top.animate.shift(UP), bottom.animate.shift(DOWN))  # 1..2
        self.left = left = Group(*(row[c] for row in self.squares for c in range(5)))
        self.right = right = Group(*(row[c] for row in self.squares for c in range(5, SIZE)))
        self.play(left.animate.shift(LEFT), right.animate.shift(RIGHT))  # 2..3
        self.windows = []
        for row in range(0, SIZE, 2):
            for col in range(0, SIZE, 2):
                block = [self.squares[r][c] for r in (row, row + 1) for c in (col, col + 1)]
                window = Group(*block, pivot=np.mean([world(s) for s in block], axis=0))
                self.windows.append(window)
                self.play(Rotate(window, math.pi), run_time=0.2)
        self.play(self.grid.animate.shift(RIGHT * 3))


def world(node: Square) -> np.ndarray:
    from manimx.animation.nodes.group import world_matrix

    return world_matrix(node)[:3, 3]


def test_the_matrix_keeps_every_square_in_place_across_each_regroup() -> None:
    scene = Matrix()
    prepared = scene.prepare()
    uids = [[square.uid for square in row] for row in scene.squares]
    start = {(r, c): np.array([c - 4.5, 4.5 - r, 0.0]) for r in range(SIZE) for c in range(SIZE)}
    # Each regroup happens at the end of a play: just before and at it, nothing moves.
    for t in (1.0, 2.0, 3.0):
        before, at = world_positions(prepared, t - 1e-6), world_positions(prepared, t)
        for uid, position in before.items():
            np.testing.assert_allclose(at[uid], position, atol=1e-4)
    turned = {key: turn(math.pi / 2, point) for key, point in start.items()}
    # Shifts inside the grid are in its frame: it turned a quarter, so its up is the world's left.
    halves = {key: point + turn(math.pi / 2, UP if key[0] < 5 else DOWN) for key, point in turned.items()}
    sides = {key: point + turn(math.pi / 2, LEFT if key[1] < 5 else RIGHT) for key, point in halves.items()}
    after_sides = world_positions(prepared, 3.0)
    for (r, c), point in sides.items():
        np.testing.assert_allclose(after_sides[uids[r][c]], point, atol=1e-6)
    # Each 2x2 block turned half a turn about its own center, then the grid shifted.
    final = world_positions(prepared, prepared.duration)
    for row in range(0, SIZE, 2):
        for col in range(0, SIZE, 2):
            block = [(r, c) for r in (row, row + 1) for c in (col, col + 1)]
            center = np.mean([sides[key] for key in block], axis=0)
            for key in block:
                expected = turn(math.pi, sides[key], center) + RIGHT * 3
                np.testing.assert_allclose(final[uids[key[0]][key[1]]], expected, atol=1e-6)


def test_a_new_group_goes_into_the_deepest_group_holding_its_members() -> None:
    scene = Matrix()
    scene.prepare()
    left, right = scene.left, scene.right
    # A window inside one side goes into that side; one across both sides
    # (columns 4 and 5) into the grid.
    for index, window in enumerate(scene.windows):
        col = 2 * (index % 5)
        assert window.parent_uid == (left.uid if col + 1 < 5 else right.uid if col >= 5 else scene.grid.uid)
    assert {node.parent_uid for node in scene.grid.children} == {scene.grid.uid}


class Pendulum(Scene):
    """A double pendulum: arm2 hangs at the end of arm1 and turns about
    it; then its parts are taken out, laid out in a row, and put back."""

    def construct(self) -> None:
        self.rod1 = Line((0.0, 0.0, 0.0), (0.0, -2.0, 0.0))
        self.bob1 = Dot().move_to((0.0, -2.0, 0.0))
        self.rod2 = Line((0.0, -2.0, 0.0), (0.0, -3.5, 0.0))
        self.bob2 = Dot().move_to((0.0, -3.5, 0.0))
        self.arm2 = Group(self.rod2, self.bob2, pivot=self.rod1.get_end())
        self.arm1 = Group(self.rod1, self.bob1, self.arm2, pivot=(0.0, 0.0, 0.0))
        self.add(self.arm1)
        self.play(Rotate(self.arm1, 0.8), Rotate(self.arm2, -1.2))  # 0..1
        parts = [self.rod1, self.bob1, self.rod2, self.bob2]
        row = Group()
        self.add(row)
        row.add(*parts)  # out of the pendulum, into a group at the top of the scene
        self.play(*(part.animate.move_to((2.0 * index - 3.0, 2.0, 0.0)) for index, part in enumerate(parts)))  # 1..2
        self.play(Restore(self.arm1), Restore(self.arm2))  # 2..3
        self.play(Rotate(self.arm1, -0.8))  # 3..4


def test_the_double_pendulum_swings_comes_apart_and_goes_back() -> None:
    scene = Pendulum()
    prepared = scene.prepare()
    swung = {
        "bob1": turn(0.8, np.array([0.0, -2.0, 0.0])),
        "bob2": turn(0.8, turn(-1.2, np.array([0.0, -3.5, 0.0]), np.array([0.0, -2.0, 0.0]))),
    }
    at_one = world_positions(prepared, 1.0)
    np.testing.assert_allclose(at_one[scene.bob1.uid], swung["bob1"], atol=1e-6)
    np.testing.assert_allclose(at_one[scene.bob2.uid], swung["bob2"], atol=1e-6)
    laid_out = world_positions(prepared, 2.0)
    np.testing.assert_allclose(laid_out[scene.bob1.uid], (-1.0, 2.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(laid_out[scene.bob2.uid], (3.0, 2.0, 0.0), atol=1e-6)
    back = world_positions(prepared, 3.0)
    np.testing.assert_allclose(back[scene.bob1.uid], swung["bob1"], atol=1e-6)
    np.testing.assert_allclose(back[scene.bob2.uid], swung["bob2"], atol=1e-6)
    assert scene.bob2.parent_uid == scene.arm2.uid and scene.arm2.parent_uid == scene.arm1.uid
    # Back in the chain: turning arm1 back carries arm2 along.
    end = world_positions(prepared, 4.0)
    np.testing.assert_allclose(end[scene.bob1.uid], (0.0, -2.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(end[scene.bob2.uid], turn(-1.2, np.array([0.0, -3.5, 0.0]), np.array([0.0, -2.0, 0.0])), atol=1e-6)
    # Before the parts were taken out, they were drawn in the pendulum.
    early = world_positions(prepared, 0.5)
    assert scene.bob2.uid in early and len(early) == 4


def test_a_node_in_a_group_moves_only_inside_construct() -> None:
    square = Square()
    Group(square)
    with pytest.raises(ValueError, match="inside construct"):
        Group(square, Square())
