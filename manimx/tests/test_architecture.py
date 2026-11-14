"""Architecture tests: the decisions of ADR-0003 (and the ones after it),
checked on the code itself, so a shortcut that breaks one fails here and
not months later.

What is checked, and why:

1. **Layers** (ADR-0003): a package imports only what its layer may
   know. Every import counts, also one inside a function: a lazy import
   still couples the code.
2. **The page alone** (ADR-0003 step 4, the playground): what the page
   runs in Pyodide imports nothing that needs the native renderer or
   processes.
3. **One page, two hosts**: the editor page asks only for paths the
   editor's API answers, and names its own files relatively, so the same
   page works with ``manimx ui`` and on a static host under any folder.
4. **No cycles between packages**: a cycle makes every package in it one
   package.

When a rule here is wrong for good reasons, change the rule and say why
in its comment (and in an ADR), rather than adding an exception.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "manimx"
VIEWS = PACKAGE / "views"

# -- 1. layers ------------------------------------------------------------------------

FORBIDDEN: dict[str, set[str]] = {
    # Foundation: render object snapshots and helpers know nothing above them.
    "robjects": {"animation", "userland", "sources", "playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project", "voice", "settings"},
    "utils": {"animation", "userland", "sources", "playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project", "voice", "settings", "robjects"},
    # 1 Model: signals, nodes, the compiler. Must not know renderers, time models, hosts.
    "animation": {"userland", "sources", "playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project", "voice", "settings", "examples"},
    "userland": {"sources", "playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project", "settings", "examples"},
    # 2 Sources: code, scene documents, recordings. Must not know who plays them.
    "sources": {"playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project"},
    "voice": {"playback", "renderer", "backends", "drivers", "port", "apps", "cli", "project"},
    # 3 Playback: timelines and runners. Must not know how a picture is made.
    "playback": {"renderer", "backends", "drivers", "port", "apps", "cli", "project", "sources"},
    # 5 Renderers: Updates in, pixels out. Must not know time, scenes or sources.
    "renderer": {"animation", "userland", "sources", "playback", "drivers", "port", "apps", "cli", "project", "voice"},
    "backends": {"animation", "userland", "sources", "playback", "drivers", "port", "apps", "cli", "project", "voice"},
    # 6 Outputs: frame sinks and exporters. Must not know hosts or applications.
    "drivers": {"port", "apps", "cli", "project"},
    # 7 Port: views and adapters. Must not know what a Service does, nor make pictures
    # itself (pictures come through an adapter, drivers/pictures.py).
    "port": {"apps", "cli", "project", "drivers", "backends", "sources", "userland"},
    # 8 Applications put packages together; the command line is the only thing above them.
    "apps": {"cli"},
}
"""Per package of manimx, the packages it must not import."""


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@cache
def _imports() -> dict[str, set[tuple[str, int]]]:
    """Per module of manimx, the manimx modules it imports and the lines."""
    found: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for path in PACKAGE.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        module = _module_name(path)
        package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                # `from .. import _core`: the name is a module of that package.
                targets = [f"{target}.{alias.name}" for alias in node.names] if target == "manimx" else [target]
            else:
                continue
            for target in targets:
                if target == "manimx" or target.startswith("manimx."):
                    found[module].add((target, node.lineno))
    return found


def _package(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_a_package_imports_only_what_its_layer_may_know(package: str) -> None:
    broken = [
        f"{module}:{line} imports {target}"
        for module, targets in sorted(_imports().items())
        if _package(module) == package
        for target, line in sorted(targets)
        if _package(target) in FORBIDDEN[package]
    ]
    assert not broken, f"{package} must not import {sorted(FORBIDDEN[package])}:\n" + "\n".join(broken)


def test_packages_import_each_other_in_no_cycle() -> None:
    graph: dict[str, set[str]] = defaultdict(set)
    for module, targets in _imports().items():
        for target, _ in targets:
            source, sink = _package(module), _package(target)
            if source and sink and source != sink:
                graph[source].add(sink)
    # `manimx/__init__.py` and the modules beside it (project, settings) are not packages: left out.
    graph = {source: {sink for sink in sinks if sink in graph or (PACKAGE / sink).is_dir()} for source, sinks in graph.items() if (PACKAGE / source).is_dir()}
    cycles = []

    def visit(node: str, path: list[str]) -> None:
        for sink in graph.get(node, ()):
            if sink in path:
                cycles.append(" -> ".join([*path[path.index(sink) :], sink]))
            elif len(path) < len(graph):
                visit(sink, [*path, sink])

    for start in graph:
        visit(start, [start])
    assert not cycles, "packages import each other in a cycle:\n" + "\n".join(sorted(set(cycles)))


def test_applications_do_not_reach_into_each_other_except_to_put_them_together() -> None:
    """An application uses another only through its package's front
    (``apps.editor``'s modules), never a private name."""
    broken = []
    for path in (PACKAGE / "apps").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and any(alias.name.startswith("_") and alias.name != "__version__" for alias in node.names):
                broken.append(f"{path.relative_to(ROOT)}:{node.lineno} imports a private name from {node.module}")
    assert not broken, "\n".join(broken)


# -- 2. the page alone ------------------------------------------------------------------

IN_THE_PAGE = (
    "manimx.apps.editor.browser",  # the editor in the page (the playground)
    "manimx.apps.playground",
    "manimx.apps.presentation",  # a deck's Service, for interactive players
    "manimx.port.page",
)
"""Modules the page imports in Pyodide."""
NOT_IN_THE_PAGE = (
    "multiprocessing.shared_memory",  # no processes in the page
    "_posixshmem",
    "_multiprocessing",
)
"""What Pyodide does not have. (The native renderer's classes are missing
from ``_core`` there too; the modules that use them may be imported, as
long as they make one only when called: checked by running the page.)"""


def test_what_the_page_runs_loads_without_the_native_renderer() -> None:
    """Imports every module the page runs with the native renderer and
    processes made unimportable, in a fresh interpreter (as Pyodide is)."""
    code = f"""
import importlib.abc, sys
class Missing(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in {NOT_IN_THE_PAGE!r}:
            raise ImportError(f"{{name}} is not in the page")
sys.meta_path.insert(0, Missing())
for name in {IN_THE_PAGE!r}:
    importlib.import_module(name)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


# -- 3. one page, two hosts --------------------------------------------------------------


def _editor_scripts() -> list[Path]:
    """The editor page and every module it loads."""
    found, waiting = [VIEWS / "index.html"], [VIEWS / "app.js"]
    while waiting:
        script = waiting.pop()
        if script in found:
            continue
        found.append(script)
        waiting.extend(VIEWS / name for name in re.findall(r'from "\./([\w.]+\.js)"', script.read_text()))
    return found


def test_the_editor_page_asks_only_what_the_api_answers() -> None:
    from manimx.apps.editor.api import EditorApi

    answered = EditorApi(None).routes()  # type: ignore[arg-type]
    asked = {route for script in _editor_scripts() for route in re.findall(r"/api/[a-z/]+[a-z]", script.read_text())}
    assert asked, "found no requests in the page"
    assert not asked - answered, f"the page asks for routes the API does not answer: {sorted(asked - answered)}"


@pytest.mark.parametrize("script", [path.name for path in _editor_scripts()])
def test_the_editor_page_names_its_files_relatively(script: str) -> None:
    """Only the API's own paths start with "/": a static host may serve
    the page from any folder (GitHub Pages: /<repository>/)."""
    text = (VIEWS / script).read_text()
    absolute = re.findall(r'(?:src|href)="/[^"]*"|fetch\(\s*["`]/(?!api/|look\b)[^"`]*', text)
    assert not absolute, f"{script} names files by absolute paths: {absolute}"


def test_only_drawing_js_opens_the_servers_socket() -> None:
    """The port is reached through drawing.js's connect(), which the page
    alone replaces (setPortConnector); a socket opened elsewhere would
    not work without a server."""
    opening = [script.name for script in _editor_scripts() if "new WebSocket(" in script.read_text()]
    assert opening == ["drawing.js"]
