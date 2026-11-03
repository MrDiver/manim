"""Scene plans: a prepared scene as data, evaluated by the core.

    plan = ScenePlan(prepared)        # once (prepared.plan makes it)
    plan.state_at(2.5)                # the render object tree at 2.5
    plan.value(square.position.x)     # what the signal has at 2.5

A :class:`ScenePlan` turns a :class:`~.scene.PreparedScene` into the
tables of the core's evaluator (``manimx._core.Evaluator``, see CORE.md):

* **signals:** every signal the scene can read, each with a slot: the
  time signals, the signals of every track, of every node in the scene
  and of the camera, and every input of a derived signal. A derived
  signal comes after its inputs, so the evaluator computes them in slot
  order.
* **tracks:** per animated root signal its base value and its entries.
  An entry's contribution is data when its animation describes it
  (:meth:`~.animations.Animation.planned_contributions`), else the core
  calls the animation back: ``Animation.contributions()`` once per
  evaluation for all its targets, with their start values. Rates are
  data for ``linear`` and ``smooth``, else called back.
* **derived signals:** offsets of :meth:`~.node.PositionMixin.follow` are
  data; every other function is called back with the input values.
* **scene graph:** every drawn node with its ``render_kind``, the slots of
  its ``render_fields`` and its ``render_children``. From the values at
  a time the core builds the render object tree (``manimx.robjects``),
  the one interface between a scene and whatever renders it.

Evaluating sets the evaluator's slots, not the Python signals: the
:class:`~.scene.PreparedScene` keeps its own state, and both can be
compared value by value (tests/test_plan.py).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from .. import _core
from ..renderer.config import ViewState
from ..robjects import RGroup, RNode
from .nodes.camera_view import camera_view_nodes, camera_views, view_cameras
from .nodes.group import Group
from .nodes.node import Node, Offset
from .scene import PreparedScene
from .signals.contributions import (
    Between,
    By,
    Contribution,
    Keyframes,
    Partial,
    Power,
    Ramp,
    To,
    Turn,
)
from .signals.kinds import (
    ArrayKind,
    ColorKind,
    ColorsKind,
    DiscreteKind,
    FactorKind,
    PathKind,
    RotationKind,
    ScalarKind,
    ScalarsKind,
    SignalKind,
)
from .signals.paths import DrawnPart
from .signals.rates import linear, smooth
from .signals.signal import DerivedSignal, Signal
from .signals.signal_tracks import Change, Entry, Placement, RateFunction, SignalTrack

_KIND_CODES: dict[type, str] = {
    ScalarKind: "scalar",
    FactorKind: "factor",
    RotationKind: "rotation",
    ColorKind: "color",
    ColorsKind: "colors",
    ScalarsKind: "scalars",
    PathKind: "path",
    ArrayKind: "array",
    DiscreteKind: "discrete",
}
"""Kinds the core implements, by exact type (a subclass may change any
operation, so it is called back like any other kind)."""


class ScenePlan:
    """A prepared scene in the core's evaluator (see the module docs)."""

    def __init__(self, scene: PreparedScene) -> None:
        self.scene = scene
        self._slots: dict[int, int] = {}
        self._signals: list[Signal] = []
        for signal in _readable_signals(scene):
            self._add_signal(signal)
        self.evaluator = _core.Evaluator(
            [_kind_code(signal.kind) for signal in self._signals],
            [signal.value for signal in self._signals],
            self.slot(scene.time.scene_time),
            self.slot(scene.time.global_time),
        )
        self._callbacks: dict[float, int] = {}
        """The callback of each placement called back, by its order."""
        # Each placement's contributions: data per target, or the index of
        # the callback that computes those without a data form.
        contributions: dict[float, list[tuple]] = {}
        for placement in scene.placements:
            if placement.order in contributions:
                # Tracks find a placement's contributions by its order, so a
                # shared order would hand one placement another's values.
                raise ValueError(f"two placements share order {placement.order}; orders must be unique in a scene")
            contributions[placement.order] = self._contributions(placement)
        for track in scene.tracks:
            entries = [_entry(entry, contributions[entry.placement.order][entry.index]) for entry in track.entries]
            self.evaluator.add_track(self.slot(track.signal), track.base, entries)
        for signal in self._signals:
            if isinstance(signal, DerivedSignal):
                self.evaluator.add_derived(self.slot(signal), [self.slot(i) for i in signal.inputs], _derivation(signal))
        self._make_graph()

    def _make_graph(self) -> None:
        roots = self.scene.roots
        self._roots = len(roots)
        self._graph_index: dict[int, int] = {}
        """Each drawn node's position in the graph, by uid."""
        described, drawn_roots, nodes = _graph_nodes(roots, self.slot, self._present, self._graph_index)
        self.graph = _core.SceneGraph(described, drawn_roots)
        """The core's scene graph."""
        self._groups: list[tuple[Node, list[int]]] = []
        """The drawn nodes with children, and the uids of those then."""
        self._note_groups(nodes)
        self._camera_views = camera_view_nodes(roots)

    def _present(self, root: Node) -> int:
        return self.slot(root.present)

    def _note_groups(self, nodes: Sequence[Node]) -> None:
        self._groups += [(node, [child.uid for child in children]) for node in nodes if (children := node.render_children())]

    def append(self, new: Sequence[Placement], tracks: Sequence[SignalTrack]) -> None:
        """Take a fragment into the plan without making it again: the
        placements ``new`` (given consecutive orders, every later placement
        moved up by as many) and the ``tracks`` whose entries or start
        values changed (:meth:`PreparedScene.append` finds them and makes
        the start values current).

        New slots are added for new roots and tracks, and each of
        ``tracks`` is set again whole (an entry inserted before later
        static ones changes their start values); the other tracks are left
        as they are.
        """
        scene = self.scene
        if new:  # orders above the one before the new ones moved up by len(new)
            first, count = min(p.order for p in new), len(new)
            anchor = first - 1  # may sit below a fraction (a hand-set curve's), which moved up too
            self._callbacks = {order + count if order > anchor else order: index for order, index in self._callbacks.items()}
        start = len(self._signals)
        new_roots = scene.roots[self._roots :]
        # A group that took in a node since: the node joins its graph node
        # (SceneGraph.add_child); only a clipping group or a group that let
        # a node go makes the graph again (Python walks every node then).
        regrouped = [(node, old) for node, old in self._groups if [child.uid for child in node.render_children()] != old]
        for root in [*new_roots, *(node for node, _ in regrouped)]:
            for node in _held(root):
                for signal in node.signals():
                    self._add_signal(signal)
        for track in tracks:
            self._add_signal(track.signal)
        added = self._signals[start:]
        if added:
            self.evaluator.add_signals([_kind_code(signal.kind) for signal in added], [signal.value for signal in added])
            for signal in added:
                if isinstance(signal, DerivedSignal):
                    self.evaluator.add_derived(self.slot(signal), [self.slot(i) for i in signal.inputs], _derivation(signal))
        contributions: dict[float, list[tuple]] = {}
        for track in tracks:
            entries = []
            for entry in track.entries:
                placement = entry.placement
                if placement.order not in contributions:
                    contributions[placement.order] = self._contributions(placement)
                entries.append(_entry(entry, contributions[placement.order][entry.index]))
            self.evaluator.replace_track(self.slot(track.signal), track.base, entries)
        if not all(node.render_kind == "group" and _only_took_in(node, old) for node, old in regrouped):
            self._make_graph()
            return
        if new_roots:
            self._roots = len(scene.roots)
            described, drawn_roots, nodes = _graph_nodes(new_roots, self.slot, self._present, self._graph_index)
            self.graph.add_nodes(described, drawn_roots)
            self._note_groups(nodes)
            self._camera_views += camera_view_nodes(new_roots)
        index = self._graph_index
        moved = list(new_roots)
        for group, old in regrouped:
            drawn = [child for child in group.render_children() if child.render_kind is not None]
            described, _, nodes = _graph_nodes(drawn, self.slot, self._present, index)
            self.graph.add_nodes(described, [])
            self._note_groups(nodes)
            known = set(old)
            for position, child in enumerate(drawn):
                if child.uid not in known:
                    self.graph.add_child(index[group.uid], index[child.uid], position)
                    moved.append(child)
        # A node that moved for the first time has had a ``parent`` signal
        # since; its graph node, described before, learns it (a no-op for
        # one described with it).
        for node in moved:
            if node.uid in index and node.parent is not None:
                self.graph.set_parent(index[node.uid], self.slot(node.parent))
        if regrouped:
            self._groups = [(node, [child.uid for child in node.render_children()]) for node, _ in self._groups]

    def _contributions(self, placement: Placement) -> list[tuple]:
        """``placement``'s contribution per target: data, or its callback
        (added on first use, given current start values after that)."""
        planned = placement.animation.planned_contributions()  # type: ignore[attr-defined]
        callback = None
        if any(form is None for form in planned):
            start_values = tuple(entry.start_value for entry in placement.entries)
            callback = self._callbacks.get(placement.order)
            if callback is None:
                callback = self._callbacks[placement.order] = self.evaluator.add_callback(placement.animation, start_values)
            else:
                self.evaluator.set_callback_start_values(callback, start_values)
        return [_contribution(form) if form is not None else ("python", callback, index) for index, form in enumerate(planned)]

    @property
    def signals(self) -> list[Signal]:
        """Every signal in the plan, in slot order."""
        return list(self._signals)

    def slot(self, signal: Signal) -> int:
        return self._slots[signal.id]

    def evaluate(self, t: float, global_time: float | None = None) -> None:
        """Set every slot to its value at compiled time ``t``, like
        :meth:`PreparedScene.evaluate` sets the signals.
        """
        self.evaluator.evaluate(t, self.scene.playing_time_at(t), t if global_time is None else global_time)

    def value(self, signal: Signal) -> Any:
        """The value of ``signal`` at the last evaluated time."""
        return self.evaluator.value(self.slot(signal))

    def version(self, signal: Signal) -> int:
        """Increases exactly when the value of ``signal`` changes."""
        return self.evaluator.version(self.slot(signal))

    def state_at(self, t: float, global_time: float | None = None, uid: int | None = None) -> RGroup:
        """The render object tree at compiled time ``t``: an RGroup (with
        uid ``uid``, by default the scene's) holding the present roots in
        the order they were added.
        """
        self.evaluate(t, global_time)
        return self.graph.snapshot(self.evaluator.state(), self.scene.uid if uid is None else uid)

    def frame_at(self, t: float, global_time: float | None = None, uid: int | None = None, camera: str | None = None) -> ViewState:
        """The view at compiled time ``t``: :meth:`state_at` seen through
        the camera named ``camera`` (None: the one ``active_camera``
        names at ``t``), with the scene's camera views.
        """
        root = self.state_at(t, global_time, uid)
        evaluator = self.evaluator
        value = lambda signal: evaluator.value(self.slot(signal))  # noqa: E731
        scene = self.scene
        if camera is None:
            camera = value(scene.active_camera) if scene.active_camera is not None else scene.camera.name
        render_camera = scene.camera_named(camera).render_camera(value)
        return ViewState(root, render_camera, camera_views(self._camera_views, value), scene.backend)

    def _add_signal(self, signal: Signal) -> None:
        if signal.id in self._slots:
            return
        if isinstance(signal, DerivedSignal):
            for source in signal.inputs:
                self._add_signal(source)  # inputs first: dependency order
        self._slots[signal.id] = len(self._signals)
        self._signals.append(signal)


def scene_graph(roots: Sequence[Node], slot: Callable[[Signal], int], present: Callable[[Node], int | None]) -> Any:
    """The core's ``SceneGraph`` of the drawn nodes under ``roots``: each
    node's ``render_kind``, uid, the slot (``slot(signal)``) of each of
    its ``render_fields`` and its drawn ``render_children``; each root with
    the slot of the signal that says whether it is shown (None: always).
    Nodes that are never drawn (cameras, values) are left out.
    """
    described, drawn_roots, _ = _graph_nodes(roots, slot, present, {})
    return _core.SceneGraph(described, drawn_roots)


def _only_took_in(group: Node, old: list[int]) -> bool:
    """Whether ``group``'s children are its ``old`` ones (by uid) in the
    same order with others put in between: nothing left it."""
    rest = iter(child.uid for child in group.render_children())
    return all(uid in rest for uid in old)  # consumes: a subsequence test


def _graph_nodes(
    roots: Sequence[Node], slot: Callable[[Signal], int], present: Callable[[Node], int | None], index: dict[int, int]
) -> tuple[list[tuple], list[tuple[int, int | None]], list[Node]]:
    """The arguments of ``SceneGraph(nodes, roots)`` or
    ``SceneGraph.add_nodes`` for the drawn nodes under ``roots`` that
    ``index`` (node uid -> position in the graph, updated) does not hold
    yet (see :func:`scene_graph`), and those nodes."""
    nodes: list[Node] = []
    first = len(index)

    def add(node: Node) -> None:
        if node.uid in index:
            return
        index[node.uid] = first + len(nodes)
        nodes.append(node)
        for child in node.render_children():
            if child.render_kind is not None:
                add(child)

    drawn_roots = [root for root in roots if root.render_kind is not None]
    for root in drawn_roots:
        add(root)
    described = []
    for node in nodes:
        children = node.render_children()
        if node.render_kind == "clipping_group" and any(child.render_kind is None for child in children):
            raise TypeError(f"{node!r}: the mask and the content of a ClippingGroup must be nodes that are drawn")
        fields = {name: slot(signal) for name, signal in node.render_fields()}
        described.append((node.render_kind, node.uid, fields, [index[child.uid] for child in children if child.uid in index]))
    return described, [(index[root.uid], present(root)) for root in drawn_roots], nodes


def snapshot(node: Node) -> RNode | None:
    """``node.snapshot()``: the render object of ``node`` (and everything
    below it) for the current values of its signals, built by the core
    like every frame's; None if it is not drawn."""
    if node.render_kind is None:
        return None
    signals: list[Signal] = []
    slots: dict[int, int] = {}

    def slot(signal: Signal) -> int:
        if signal.id not in slots:
            slots[signal.id] = len(signals)
            signals.append(signal)
        return slots[signal.id]

    graph = scene_graph([node], slot, lambda root: None)
    state = _core.FrameState([_kind_code(signal.kind) for signal in signals], [signal.value for signal in signals])
    children = graph.snapshot(state, 0).children
    return children[0] if children else None


def _readable_signals(scene: PreparedScene) -> list[Signal]:
    """Every signal evaluation sets or a snapshot reads."""
    signals: list[Signal] = [scene.time.scene_time, scene.time.global_time]
    signals += [track.signal for track in scene.tracks]
    for root in scene.roots:
        for node in _held(root):
            signals += node.signals()
    for camera in scene.cameras:
        signals += camera.signals()
    if scene.active_camera is not None:
        signals.append(scene.active_camera)
    for camera in view_cameras(scene.roots):
        signals += camera.signals()
    return signals


def _held(root: Node) -> Iterator[Node]:
    """``root.family()`` and every node a group below it held at some time
    (a node that moved away is still drawn there before it moved)."""
    seen: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.uid in seen:
            continue
        seen.add(node.uid)
        yield node
        family = [member for member in node.family() if member is not node] if not isinstance(node, Group) else node.children
        stack.extend(reversed([*family, *node.render_children()]))


def _kind_code(kind: SignalKind) -> tuple[str, SignalKind]:
    return (_KIND_CODES.get(type(kind), "python"), kind)


def _entry(entry: Entry, contribution: tuple) -> tuple:
    placement = entry.placement
    return (
        placement.start,
        placement.duration,
        _rate(placement.rate),
        entry.mode is Change.RELATIVE,
        entry.start_value,
        contribution,
    )


def _rate(rate: RateFunction) -> tuple:
    if rate is linear:
        return ("linear",)
    if rate is smooth:
        return ("smooth", 10.0)
    return ("python", rate)


def _contribution(planned: Contribution) -> tuple:
    if isinstance(planned, To):
        return ("to", planned.value)
    if isinstance(planned, By):
        return ("by", planned.change)
    if isinstance(planned, Ramp):
        return ("ramp", planned.factor, planned.remaining)
    if isinstance(planned, Power):
        return ("power", planned.base)
    if isinstance(planned, Turn):
        return ("turn", planned.axis, planned.angle)
    if isinstance(planned, Keyframes):
        return ("keyframes", planned.run_time, list(planned.times), list(planned.values))
    if isinstance(planned, Between):
        return ("between", planned.start, planned.end, planned.lower, planned.upper)
    if isinstance(planned, Partial):
        return ("partial", planned.points, planned.lower, planned.upper, planned.reverse)
    raise TypeError(f"unknown contribution {planned!r}")


def _derivation(signal: DerivedSignal) -> tuple:
    function = signal.function
    if isinstance(function, Offset):
        return ("offset", function.offset)
    if isinstance(function, DrawnPart):
        return ("drawn_part",)
    return ("python", function)


__all__ = ["ScenePlan", "scene_graph", "snapshot"]
