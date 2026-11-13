"""The playground: scenes written in the browser, run and drawn in the page.

    service = playground_service(code, clock)      # in Pyodide, by views/playground.html
    host = PageHost(lambda clock: playground_service(code, clock), post)

The playground page (views/playground.html) has a code editor (Monaco)
and a canvas. Run hands the code to Python in the page (Pyodide, with
manimx built without the renderer, ADR-0003 step 4); the code's last
Scene or Presentation becomes a Service behind a port in the page
(port/page.py), and the page draws the scene changes it sends with the
browser renderer. Keys and pointer presses go up as they do when
presenting, so widgets and games work.

Put together from (ADR-0003): code typed in the page (sources), a
PresentationRunner on the page's clock (drivers), the port in the page
with no pictures (every view draws), drawing.js and the browser
renderer. Nothing here is new machinery: the Service is the
presentation's.

Decisions:

* **The last class defined runs.** Code may define helpers and several
  scenes; the one written last is the one being worked on.
* **A Scene runs as a deck of one slide** (``load_presentation``), so
  clicks, widgets and games behave as when presenting it.
* **Errors are Python's,** raised to the page, which shows them under
  the editor; the scene shown before stays.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

from ..animation.presentation import Presentation
from ..animation.scene import Scene
from ..renderer.config import RenderConfig
from .presentation import PresentationService, load_presentation

MODULE = "playground"
"""The name the page's code runs under (its classes' ``__module__``)."""


def playground_class(code: str) -> type[Scene] | type[Presentation]:
    """The last Scene or Presentation subclass ``code`` defines."""
    module = types.ModuleType(MODULE)
    exec(compile(code, "<playground>", "exec"), module.__dict__)  # noqa: S102 - the page's own code, in the page
    found = [
        value
        for value in module.__dict__.values()
        if isinstance(value, type) and issubclass(value, (Scene, Presentation)) and value not in (Scene, Presentation) and value.__module__ == MODULE
    ]
    if not found:
        raise ValueError("The code defines no Scene to run. Write a class like: class Hello(Scene): def construct(self): ...")
    return found[-1]


def playground_service(code: str, clock: Any, width: int = 1280) -> PresentationService:
    """A Service running ``code``'s last scene on ``clock``."""
    import sys

    target = playground_class(code)
    module = types.ModuleType(MODULE)
    module.__dict__[target.__name__] = target
    sys.modules[MODULE] = module
    deck = load_presentation(f"{MODULE}:{target.__name__}")
    return PresentationService(deck, clock=clock, config=RenderConfig(pixel_width=width, pixel_height=round(width * 9 / 16)))


EXAMPLE = '''from manimx import *


class Hello(Scene):
    """Press a key or click: the square turns."""

    def construct(self):
        square = Square(side_length=2, fill_opacity=1.0)
        circle = Circle(radius=0.8).shift(LEFT * 3)
        self.add(square, circle)
        self.play(square.animate.shift(RIGHT * 2).rotate(PI / 2), run_time=1.5)
        self.play(circle.animate.shift(RIGHT * 2), run_time=1)
        self.next_click(offline=1.0)
        self.play(square.animate.rotate(PI), run_time=1)
'''
"""What the playground opens with."""


def export_playground(folder: str | Path, wheel: str | Path) -> Path:
    """A folder to put on any web server: the playground page
    (``index.html``), drawing.js, the browser renderer (pkg/) and
    ``wheel``, manimx built for Pyodide without the renderer
    (scripts/build-playground.sh). Returns the folder."""
    import json
    import shutil
    from importlib import resources

    folder, wheel = Path(folder), Path(wheel)
    folder.mkdir(parents=True, exist_ok=True)
    views = resources.files("manimx").joinpath("views")
    (folder / "index.html").write_bytes(views.joinpath("playground.html").read_bytes())
    (folder / "drawing.js").write_bytes(views.joinpath("drawing.js").read_bytes())
    package = Path(str(views.joinpath("pkg")))
    if not (package / "_core_bg.wasm").exists():
        raise FileNotFoundError("the browser renderer is not built: wasm-pack build (core/README.md) into manimx/views/pkg")
    shutil.copytree(package, folder / "pkg", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".gitignore", "README.md", "package.json"))
    shutil.copy(wheel, folder / wheel.name)
    (folder / "playground.json").write_text(json.dumps({"wheel": wheel.name}))
    return folder


__all__ = ["EXAMPLE", "export_playground", "playground_class", "playground_service"]
