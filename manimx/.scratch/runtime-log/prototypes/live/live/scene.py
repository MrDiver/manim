"""The authoring side: a Scene with live holds and handlers (design.md §2).

``Scene`` here is manimx's Scene plus three methods, under the same name:

* ``next_click(offline=1.0)``: live, a hold on ``click:<n>``; offline a wait.
* ``on(name, fn)``: run ``fn`` at "now" when input/event ``name`` arrives.
* ``play_live(simulation)``: a game (a manimx ``Simulation`` that is not
  baked) runs live until ``<name>:end``; its segment ends with that hold.

``compile_scene`` runs construct() once with a FragmentCompiler that is kept
afterwards, for any manimx Scene (also ones that do not use this class).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from manimx.animation import Scene as _Scene
from manimx.animation import Simulation
from manimx.animation.authoring import _active
from manimx.animation.scene import PreparedScene, SceneCompiler

CLICK = "click"


class FragmentCompiler(SceneCompiler):
    """A SceneCompiler kept alive after construct() to compile fragments.

    While a fragment compiles, authoring reads see the value at the
    cursor ("now"), not the value after the whole static scene."""

    fragment_mode = False

    def current_value(self, signal):
        track = self.tracks.get(signal.id)
        if self.fragment_mode and track is not None:
            return track.value_at(self.cursor)
        return super().current_value(signal)


@dataclass
class LivePart:
    """One ``play_live`` call: where it sits in the static Log."""

    simulation: Simulation
    name: str
    segment: int
    begin: float
    """Compiled time the game starts at (the cursor at play_live)."""
    anchor_count: int
    """How many placements were authored before it (its order anchor)."""


def simulation_name(simulation: Simulation) -> str:
    return getattr(simulation, "name", None) or type(simulation).__name__.lower()


def call_handler(handler: Callable, value: Any) -> None:
    """Handlers take the input's value or nothing."""
    try:
        wanted = len(inspect.signature(handler).parameters)
    except (TypeError, ValueError):
        wanted = 1
    handler(value) if wanted else handler()


class Scene(_Scene):
    live = False
    """Set by SceneRunner before compiling: next_click and play_live hold."""

    def __init__(self) -> None:
        super().__init__()
        self.handlers: dict[str, list[Callable]] = {}
        self.live_parts: list[LivePart] = []
        self.clicks = 0

    def on(self, name: str, handler: Callable) -> None:
        self.handlers.setdefault(name, []).append(handler)

    def next_click(self, offline: float = 1.0) -> None:
        if self.live:
            self.wait_for(f"{CLICK}:{self.clicks}")
            self.clicks += 1
        elif offline > 0:
            self.wait(offline)

    def play_live(self, simulation: Simulation) -> None:
        """Live: the game runs from the cursor until ``<name>:end``.
        Offline (no inputs ever): it takes no time and ``<name>:end``
        handlers registered *before* it run inline; handlers registered
        after it run at construct()'s end (see _prepare)."""
        name = simulation_name(simulation)
        compiler = self._compiler
        if not self.live:
            self._offline_ends.append(name)
            return
        if any(p.end > compiler.cursor + 1e-12 for p in compiler.placements):
            raise ValueError(
                f"play_live({name}): a static animation still runs at the cursor; a live Simulation's "
                "segment may not overlap static animations (add a wait or play it before)"
            )
        self.live_parts.append(LivePart(simulation, name, len(compiler.segments), compiler.cursor, len(compiler.placements)))
        self.wait_for(f"{name}:end")

    _offline_ends: list[str]

    def _prepare(self) -> PreparedScene:
        self._offline_ends = []
        prepared, compiler = compile_scene(self, finish_offline=True)
        return prepared


def compile_scene(scene: _Scene, finish_offline: bool = False) -> tuple[PreparedScene, FragmentCompiler]:
    """Scene._prepare with a FragmentCompiler that is returned too."""
    compiler = FragmentCompiler(scene.time)
    compiler.timeline_signals.update(signal.id for signal in scene._camera.signals())
    scene._compiler = compiler
    token = _active.set(compiler)
    try:
        scene.construct()
        if finish_offline:  # offline games end at once: their end handlers run in place
            for name in getattr(scene, "_offline_ends", []):
                for handler in scene.handlers.get(f"{name}:end", []):
                    call_handler(handler, None)
    finally:
        _active.reset(token)
        scene._compiler = None
    prepared = compiler.finish(scene.time, scene._camera)
    prepared.backend = scene.backend
    nodes = {node.uid: node for root in prepared.roots for node in root.family()}
    if any([node.after_prepare(prepared) for node in nodes.values()]):
        prepared.refresh()
    return prepared, compiler
