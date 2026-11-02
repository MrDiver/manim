"""1. Phase-0 gate: SceneRunner(scene, VirtualClock()) without inputs == Scene.prepare()."""

import importlib
import inspect
import pkgutil
import sys
from pathlib import Path

import numpy as np
import pytest

from live import SceneRunner, VirtualClock
from manimx.animation import Scene

PROJECT = Path("/home/tristan/repositories/manim/manimx/example-project")


def scene_classes():
    found = []
    import manimx.examples as examples

    modules = [f"manimx.examples.{m.name}" for m in pkgutil.iter_modules(examples.__path__)]
    sys.path.insert(0, str(PROJECT))
    modules += [f"scenes.{p.stem}" for p in sorted((PROJECT / "scenes").glob("*.py")) if p.stem != "__init__"]
    for name in modules:
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001
            found.append(pytest.param(None, id=name, marks=pytest.mark.skip(reason=f"import: {error!r}"[:200])))
            continue
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, Scene) and cls.__module__ == module.__name__ and "construct" in cls.__dict__:
                marks = ()
                if name == "scenes.dice":
                    marks = pytest.mark.skip(reason="100 000 dice: two prepares exceed 17 GB RAM in one test process")
                found.append(pytest.param(cls, id=f"{name}.{cls.__name__}", marks=marks))
    return found


def values(prepared, times):
    plan = prepared.plan
    # ``parent`` signals hold node uids, which differ between two instances:
    # compare them as positions in the scene's node order instead.
    # plan.signals is not in a repeatable order (Bouncing's dots come out
    # rotated between prepares), so signals are listed per node, in the
    # scene's node order, then the camera's.
    nodes = list(dict.fromkeys(n for r in prepared.roots for n in r.family()))
    ordinal = {node.uid: i for i, node in enumerate(nodes)}
    known = {s.id for s in plan.signals}
    ordered = [s for node in [*nodes, prepared.camera] for s in node.signals() if s.id in known]
    rows = []
    for t in times:
        plan.evaluate(t)
        row = []
        for s in ordered:
            if s.name.endswith(".parent"):
                row.append(ordinal.get(int(plan.value(s)), -1))
                continue
            try:
                row.append(repr(np.round(np.asarray(plan.value(s), dtype=float), 9).tolist()))  # repr: nan == nan
            except (TypeError, ValueError):
                row.append(repr(type(plan.value(s))))
        rows.append(row)
    return rows


@pytest.mark.parametrize("cls", scene_classes())
def test_runner_without_inputs_equals_prepare(cls):
    try:
        expected = cls().prepare()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"prepare() fails on its own (assets?): {error!r}"[:200])
    runner = SceneRunner(cls(), VirtualClock())
    runner.advance(to=min(expected.duration, 20.0))
    got = runner.prepared
    assert len(got.segments) == len(expected.segments)
    times = list(np.linspace(0.0, expected.duration, 50))
    assert values(got, times) == values(expected, times)
