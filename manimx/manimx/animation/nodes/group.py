"""Group: a node that only holds others; it snapshots to an RGroup.

A node is in one group at any time, and it can move to another while a
scene is composed (a regroup):

    grid = Group(*squares)                  # every square in grid
    top = Group(*squares[:50])              # now the top half is in top,
                                            # and top is in grid
    self.play(top.animate.shift(UP))        # moves only the top half
    self.play(grid.animate.rotate(PI))      # still moves every square

A regroup is instant and keeps every node where it is in the world: the
node's own position, rotation and scale are set again, at that moment,
relative to the group it moves into (:func:`rebase`). A new group made
of nodes that are already in groups goes into the deepest group holding
all of them, where the first of them was, so the groups above keep
moving everything below them. A group remembers where each node that
left it sat, and :class:`~manimx.userland.Restore` flies them back.

Values are read as authoring code sees them (after everything recorded
so far, see authoring.py), so a regroup in the middle of a ``start``ed
animation sees where that animation ends.

The render side (core/src/evaluation/scene_graph.rs): a node that moved
has a ``parent`` signal (the uid of the group holding it then) and is a
child of every group it was ever in; each group draws the ones whose
``parent`` is that group. A node that never moved has no such signal.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence

import numpy as np
import quaternion

from ...robjects.transform import quaternion_from_rotation_matrix
from .. import authoring
from ..signals.kinds import DISCRETE
from ..signals.signal import RootSignal
from ..signals.signal_tracks import Change
from .node import Node, PositionMixin, RotationMixin, ScalableMixin, adopt, find, find_all


class Group(PositionMixin, RotationMixin, ScalableMixin, Node):
    """Holds other nodes; its transform and alpha apply to all of them.

    ``pivot``: where the group's own origin is, in world space; rotating
    or scaling the group turns it about that point. With a pivot, the
    nodes keep where they are in the world.
    """

    render_kind = "group"

    def __init__(
        self, *children: Node, name: str | None = None, tags: Iterable[str] = (), pivot: Sequence[float] | None = None
    ) -> None:
        super().__init__(name, tags=tags)
        self.children: list[Node] = []
        self._drawn: list[Node] | None = None
        """Every node ever in this group, in drawing order, once one has
        left it (None: the children)."""
        self._left: dict[int, tuple[Node, np.ndarray]] = {}
        """Nodes that moved out, with their local matrix when they left."""
        self._structure_listeners: list[Callable[[Group], None]] = []
        authoring.register_group(self)
        if pivot is None and all(child.parent_uid is None for child in children):
            self.add(*children)
        else:
            _gather(self, children, pivot)

    def add(self, *children: Node) -> Group:
        """Put ``children`` at the end of the group. A node not in a group
        yet keeps its own position, rotation and scale, now relative to
        this group; a node in another group moves here keeping where it is
        in the world (a regroup, see the module docs)."""
        for child in children:
            if child.parent_uid is None:
                adopt(self, child)
                self._take(child)
            elif child.parent_uid != self.uid:
                move(child, self)
        self._changed()
        return self

    def on_structure_change(self, listener: Callable[[Group], None]) -> None:
        """Call ``listener(group)`` whenever children are added or move
        away, so signals computed from a family, such as bounds(), rebind
        their inputs while the scene is composed."""
        self._structure_listeners.append(listener)

    def former_members(self) -> list[tuple[Node, np.ndarray]]:
        """The nodes that moved out of this group and are elsewhere now,
        each with its local matrix (in this group) when it left."""
        return [(node, local) for node, local in self._left.values() if node.parent_uid != self.uid]

    def find(self, name: str) -> Node:
        """The one node named ``name`` in this group's subtree; raises a
        LookupError (with close names) for none or several."""
        return find(self, name)

    def find_all(self, name: str | None = None, tags: Iterable[str] = ()) -> list[Node]:
        """Every node in this group's subtree named ``name`` (if given)
        that has all of ``tags``, in tree order; possibly empty."""
        return find_all(self, name, tags)

    def family(self) -> Iterator[Node]:
        yield self
        for child in self.children:
            yield from child.family()

    def render_children(self) -> list[Node]:
        """Every node ever in the group: the core draws each one while its
        ``parent`` is this group (see the module docs)."""
        return self.children if self._drawn is None else self._drawn

    # -- membership -----------------------------------------------------------

    def _take(self, child: Node, before: Node | None = None) -> None:
        """Put ``child`` into the lists (it is adopted already): before
        ``before`` if given, else where it was drawn before, else last."""
        drawn = self._drawn
        if drawn is not None and not any(node is child for node in drawn):
            at = _index(drawn, before) if before is not None else len(drawn)
            drawn.insert(at, child)
        if before is not None:
            self.children.insert(_index(self.children, before), child)
        elif drawn is not None:
            order = {node.uid: index for index, node in enumerate(drawn)}
            self.children.append(child)
            self.children.sort(key=lambda node: order[node.uid])
        else:
            self.children.append(child)
        self._left.pop(child.uid, None)

    def _release(self, child: Node) -> None:
        """``child`` moves out: it stays drawn here while its ``parent``
        says so (before the move)."""
        if self._drawn is None:
            self._drawn = list(self.children)
        self.children.remove(child)
        self._left[child.uid] = (child, local_matrix(child))
        self._changed()

    def _changed(self) -> None:
        for listener in list(self._structure_listeners):
            listener(self)


def move(node: Node, group: Group, before: Node | None = None) -> None:
    """Move ``node`` into ``group`` now, keeping it where it is in the
    world (see the module docs). Only while a scene is composed, for a
    node already in a group."""
    if any(member is group for member in node.family()):
        raise ValueError(f"{node!r} cannot go into {group!r}: it holds {group!r}")
    old = node.parent_uid
    world = _leave(node)
    compiler = authoring.active_compiler()
    shown = compiler is not None and node.uid in compiler.present
    if shown:
        compiler.remove([node])  # drawn through the group from now on
    node.parent_uid = group.uid
    group._take(node, before)
    _set_parent(node, group.uid, before=old if old is not None else 0 if shown else None)
    if compiler is not None:
        compiler.joined(group, node)
    rebase(node, np.linalg.inv(world_matrix(group)) @ world)
    group._changed()


def take_out(node: Node) -> None:
    """Take ``node`` out of its group to the top of the scene, keeping it
    where it is in the world (``Scene.add`` of a node in a group)."""
    old = node.parent_uid
    world = _leave(node)
    node.parent_uid = None
    _set_parent(node, 0, before=old)
    rebase(node, world)


def _leave(node: Node) -> np.ndarray:
    """``node`` leaves its group (if any); its world matrix before."""
    world = world_matrix(node)
    if node.parent_uid is not None:
        former = holder(node.parent_uid)
        if not isinstance(former, Group):
            raise ValueError(f"{node!r} is the mask or content of {former!r} and cannot move to another group")
        former._release(node)
    return world


def _set_parent(node: Node, uid: int, before: int | None) -> None:
    """Record ``node``'s holder from now on (``uid``, 0: the top of the
    scene) in its ``parent`` signal. The signal is made, starting at
    ``before``, for a node that moved from a group or from the top of the
    scene; ``before`` None: it came from nowhere (it is in its one group)."""
    if node.parent is None:
        if before is None:
            return
        node.parent = RootSignal(before, DISCRETE, name=f"{node.name}.parent")
    compiler = authoring.active_compiler()
    if compiler is not None:
        compiler.join_timeline(node.parent, like=node.alpha)
    authoring.change(node.parent, Change.ABSOLUTE, uid)


def _gather(group: Group, members: Sequence[Node], pivot: Sequence[float] | None) -> None:
    """``Group(*members)`` of nodes already in groups, or with a pivot:
    the group goes into the deepest group holding all of them, where the
    first of them was, and they move into it."""
    parent, first = _common_holder(members)
    compiler = authoring.active_compiler()
    if parent is not None:
        adopt(parent, group)
    if pivot is not None:
        # Before the group is on the timeline: where it always is.
        inside = world_matrix(parent) if parent is not None else np.eye(4)
        point = np.linalg.inv(inside) @ np.append(np.asarray(pivot, dtype=np.float64).reshape(3), 1.0)
        for axis, component in zip(group.position.axes, point[:3], strict=True):
            axis.set(float(component))
    if parent is not None:
        parent._take(group, before=first)
        if compiler is not None:
            compiler.joined(parent, group)
        parent._changed()
    for member in members:
        if member.parent_uid is None and pivot is None:
            adopt(group, member)
            group._take(member)
        else:
            move(member, group)
    if parent is None and compiler is not None and any(compiler.is_shown(member) for member in members):
        compiler.add([group])
    group._changed()


def _common_holder(members: Sequence[Node]) -> tuple[Group | None, Node | None]:
    """The deepest group holding every one of ``members`` (None: no
    group does), and the node in it that holds the first member."""
    chains = []
    for member in members:
        chain = [member]  # the member and its holders, upwards
        while chain[-1].parent_uid is not None:
            chain.append(holder(chain[-1].parent_uid))
        chains.append(chain)
    if not chains or any(len(chain) == 1 for chain in chains):
        return None, None
    common = {node.uid for node in chains[0][1:]}
    for chain in chains[1:]:
        common &= {node.uid for node in chain[1:]}
    for index, node in enumerate(chains[0][1:], start=1):
        if node.uid in common:
            if not isinstance(node, Group):
                return None, None
            return node, chains[0][index - 1]
    return None, None


def holder(uid: int) -> Node:
    """The group (or clipping group) with uid ``uid``, as the scene being
    composed knows it."""
    compiler = authoring.active_compiler()
    found = compiler.groups.get(uid) if compiler is not None else None
    if found is None:
        raise ValueError("a node in a group can move to another group only inside construct(), with both groups made or added there")
    return found


# -- transforms -----------------------------------------------------------------


def local_matrix(node: Node) -> np.ndarray:
    """``T @ R @ S`` of ``node``'s own position, rotation and scale (a
    missing part is the identity), as authoring code sees them now."""
    matrix = np.eye(4)
    if isinstance(node, RotationMixin):
        matrix[:3, :3] = quaternion.as_rotation_matrix(authoring.current(node.rotation).normalized())
    if isinstance(node, ScalableMixin):
        matrix[:3, :3] *= [authoring.current(axis) for axis in node.scale.axes]
    if isinstance(node, PositionMixin):
        matrix[:3, 3] = [authoring.current(axis) for axis in node.position.axes]
    return matrix


def world_matrix(node: Node | None) -> np.ndarray:
    """``node``'s matrix in the world: its own and every holder's."""
    matrix = np.eye(4)
    while node is not None:
        matrix = local_matrix(node) @ matrix
        node = holder(node.parent_uid) if node.parent_uid is not None else None
    return matrix


def rebase(node: Node, matrix: np.ndarray) -> None:
    """Set ``node``'s position, rotation and scale to the local matrix
    ``matrix``; only the parts that change are set."""
    for signal, value in placement_changes(node, matrix):
        authoring.change(signal, Change.ABSOLUTE, value)


def placement_changes(node: Node, matrix: np.ndarray) -> list[tuple[RootSignal, object]]:
    """``(signal, value)`` for each part of ``node``'s position, rotation
    and scale that differs from the local matrix ``matrix``. Raises if
    ``node`` lacks a part that would be needed, or for a shear."""
    if np.allclose(matrix, local_matrix(node), atol=1e-12):
        return []
    changes: list[tuple[RootSignal, object]] = []
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if np.linalg.det(linear) < 0:
        scale[0] = -scale[0]
    rotation = linear / np.where(scale == 0, 1.0, scale)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError(f"{node!r} cannot keep its place in the new group: that would need a shear (a scaled group turned against it)")
    parts = {
        "position": (PositionMixin, matrix[:3, 3], np.zeros(3)),
        "scale": (ScalableMixin, scale, np.ones(3)),
    }
    for part, (mixin, value, identity) in parts.items():
        if isinstance(node, mixin):
            for axis, component in zip(getattr(node, part).axes, value, strict=True):
                if not np.isclose(authoring.current(axis), component, atol=1e-12):
                    changes.append((axis, float(component)))
        elif not np.allclose(value, identity, atol=1e-9):
            raise ValueError(f"{node!r} cannot keep its place in the new group: it has no {part}")
    if isinstance(node, RotationMixin):
        if not np.allclose(quaternion.as_rotation_matrix(authoring.current(node.rotation).normalized()), rotation, atol=1e-12):
            changes.append((node.rotation, quaternion_from_rotation_matrix(rotation)))
    elif not np.allclose(rotation, np.eye(3), atol=1e-9):
        raise ValueError(f"{node!r} cannot keep its place in the new group: it has no rotation")
    return changes


def _index(nodes: list[Node], node: Node) -> int:
    return next(index for index, other in enumerate(nodes) if other is node)


__all__ = ["Group", "holder", "local_matrix", "move", "placement_changes", "rebase", "world_matrix"]
