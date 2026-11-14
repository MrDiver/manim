"""The playground: the editor as a static web page, manimx running in it.

    export_playground("site", wheel, example="example-project")
    # python -m http.server -d site   or any static host (GitHub Pages)

The playground is the editor of ``manimx ui`` (views/index.html, with
its timeline, inspector, Script and Code tabs) with no server: the page
loads Pyodide and manimx built without the renderer (ADR-0003 step 4),
and views/host.js answers the page's requests with the editor's own API
running in the page (apps/editor/browser.py). The browser renderer
(pkg/, WebAssembly and WebGPU) draws the frame.

The project is kept where the browser can keep it (views/stores.js): a
folder on disk where the File System Access API exists (Chrome, Edge),
else IndexedDB, with a ZIP to bring one in and take it out. A first
visit gets the example project (``example.zip``).

Put together from (ADR-0003): the editor's Preview, API and port
(apps/editor), the page host (port/page.py), drawing.js and the browser
renderer. Nothing here is new machinery: this module only writes the
folder.

Decisions:

* **One page for both hosts.** The build copies views/ as it is and
  marks index.html with ``<meta name="manimx-host" content="browser">``;
  everything else is decided in the page.
* **Every build has its own file names for the browser.** Modules,
  styles and scripts are named with ``?v=<build>`` (a hash of what was
  built), and host.js fetches the wheel and editor.json past the cache:
  a static server says nothing about caching, so a browser would keep
  running the last build's code after a rebuild.
* **``.nojekyll``**: GitHub Pages leaves out files starting with ``_``
  without it, and the browser renderer is ``pkg/_core.js``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from importlib import resources
from pathlib import Path

from .editor.browser import zip_project

HOST_MARK = '<meta name="manimx-host" content="browser">'
"""What tells views/host.js that the page runs alone."""
LEFT_OUT = {"pkg", "playground.html"}
"""Files of views/ not copied as they are (pkg/ is copied without its
build files)."""


def export_playground(folder: str | Path, wheels: str | Path | list[str | Path], example: str | Path | None = None) -> Path:
    """Write the playground into ``folder``: views/ (index.html marked to
    run alone), the browser renderer (pkg/), ``wheels`` (manimx built for
    Pyodide, and what Pyodide lacks of its dependencies, as Typst:
    scripts/build-playground.sh), ``editor.json`` naming them, and the
    project in ``example`` as ``example.zip``. Returns the folder."""
    folder = Path(folder)
    wheels = [Path(wheel) for wheel in (wheels if isinstance(wheels, list) else [wheels])]
    folder.mkdir(parents=True, exist_ok=True)
    views = Path(str(resources.files("manimx").joinpath("views")))
    package = views / "pkg"
    if not (package / "_core_bg.wasm").exists():
        raise FileNotFoundError("the browser renderer is not built: wasm-pack build (core/README.md) into manimx/views/pkg")
    copied = sorted(path for path in views.iterdir() if path.is_file() and path.name not in LEFT_OUT)
    digest = hashlib.sha256()
    for wheel in wheels:
        digest.update(wheel.read_bytes())
    for path in copied:
        digest.update(path.read_bytes())
    build = digest.hexdigest()[:12]
    for path in copied:
        if path.suffix in (".js", ".html", ".css"):
            (folder / path.name).write_text(versioned(path.read_text(), build))
        else:
            shutil.copy(path, folder / path.name)
    page = (folder / "index.html").read_text()
    (folder / "index.html").write_text(page.replace("<head>", f"<head>\n  {HOST_MARK}", 1))
    shutil.copytree(package, folder / "pkg", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".gitignore", "README.md", "package.json"))
    glue = folder / "pkg" / "_core.js"
    glue.write_text(glue.read_text().replace("'_core_bg.wasm'", f"'_core_bg.wasm?v={build}'"))
    for wheel in wheels:
        shutil.copy(wheel, folder / wheel.name)
    (folder / "editor.json").write_text(json.dumps({"wheels": [wheel.name for wheel in wheels]}))
    if example is not None:
        (folder / "example.zip").write_bytes(zip_project(example))
    (folder / ".nojekyll").write_text("")
    return folder


_LOCAL = re.compile(r"""((?:from|import)\s*\(?\s*|(?:src|href)=)(["'])(\./)?([\w./-]+\.(?:js|css))\2""")


def versioned(text: str, build: str) -> str:
    """``text`` with the page's own modules, scripts and styles named
    ``name?v=build``, so a browser loads them anew after a rebuild."""
    return _LOCAL.sub(lambda match: f"{match[1]}{match[2]}{match[3] or ''}{match[4]}?v={build}{match[2]}", text)


__all__ = ["HOST_MARK", "export_playground", "versioned"]
