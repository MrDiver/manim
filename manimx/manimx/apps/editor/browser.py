"""The editor in the page: the same Preview, API and port, hosted by Pyodide.

    editor = BrowserEditor("/project", post)        # by views/host.js, in Pyodide
    status, kind, body = editor.request("GET", "/api/timeline", b"")
    editor.receive(text)                            # an up-message of the port's view
    editor.changes()                                # files written since last asked

The editor page (views/index.html) is the same page as with ``manimx ui``.
On a static host (GitHub Pages, ``scripts/build-playground.sh``) the page
loads Pyodide and manimx built without the renderer (ADR-0003 step 4),
and views/host.js answers its ``fetch("/api/...")`` with
:meth:`BrowserEditor.request` and its port socket with a
:class:`~manimx.port.page.PageHost`. Nothing of the editor is written
twice: :class:`~.server.Preview`, :class:`~.api.EditorApi`, the
:class:`~.editing.ProjectEditor` and the reloader are the ones the
server uses.

The project lives in Pyodide's file system under ``root``. Where it is
kept is the page's business (views/stores.js: IndexedDB, or a real
folder through the File System Access API): the page copies it in at the
start, and after every request copies out what :meth:`changes` names.

Put together from: a Preview with no pictures (the page draws) and no
render job (no processes in the page), a ProjectEditor that saves at
once (no threads), a ProjectReloader asked after each saved file
instead of watching.

Decisions:

* **Files, not a file protocol.** Python reads and writes the project
  with pathlib as everywhere; the page's store is synchronized around
  it. So the editor, the project loader and scene imports need no
  second way to reach files.
* **What changed is found by looking** (modification times and sizes,
  :meth:`changes`), not by hooking every write, so a write anywhere in
  manimx (an asset, a script, manimx.json) is kept.
* **A ZIP is the way in and out** of browser storage (:func:`zip_project`,
  :func:`unzip_project`), with Python's zipfile: no JS library.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...playback.timing import Timeline
from ...port.page import PageHost
from ...port.port import NoPictures
from ...project import Project
from .editing import ProjectEditor
from .reload import ProjectReloader
from .server import Preview

SKIPPED = {"__pycache__", "renders", "node_modules"}
"""Folders never copied out of the page, besides hidden ones."""


def preview_settings(project: Project) -> Any:
    """The project's render settings for previews (as ``manimx ui``)."""
    return project.render_settings(project.preview_settings())


class BrowserEditor:
    """The project in ``root`` (Pyodide's file system), edited in the page."""

    def __init__(self, root: str | Path, post: Callable[[str | bytes], None]) -> None:
        self.root = Path(root).resolve()
        self.editor = ProjectEditor(self.root, preview_settings, save_delay=0)
        project = Project.load(self.root)
        self.preview = Preview(Timeline(), preview_settings(project), title=project.name, editor=self.editor, pictures=NoPictures(), render=False)
        self.reloader = ProjectReloader(self.preview, self.root, preview_settings, editor=self.editor)
        self.preview.saved = lambda path: self.reloader.check()
        self.reloader.reload()
        self._seen = self._snapshot()
        self.host = PageHost(None, post, port=self.preview.port)

    def request(self, method: str, target: str, body: Any = b"") -> tuple[int, str, bytes]:
        """The answer to the page's ``fetch`` of ``target``: status, type, body."""
        if hasattr(body, "to_bytes"):  # a Uint8Array from the page
            body = body.to_bytes()
        answer = self.preview.api.answer(method, target, bytes(body) if body is not None else b"")
        return int(answer.status), answer.content_type, answer.body

    def receive(self, text: str) -> None:
        """An up-message of the page's port view (wire text)."""
        self.host.receive(text)

    def reconnect(self) -> None:
        """The page's view connected again: send it everything."""
        self.host.receive('{"type": "ViewOpened"}')

    def check(self) -> bool:
        """Reload what files changed outside the API (an imported ZIP)."""
        return self.reloader.check()

    def changes(self) -> tuple[list[str], list[str]]:
        """Files written and files removed since the last call, relative
        to the root: what the page copies to its store."""
        now = self._snapshot()
        written = sorted(name for name, stamp in now.items() if self._seen.get(name) != stamp)
        removed = sorted(name for name in self._seen if name not in now)
        self._seen = now
        return written, removed

    def _snapshot(self) -> dict[str, tuple[int, int]]:
        return {name: (stat.st_mtime_ns, stat.st_size) for name, stat in walk(self.root)}


def walk(root: Path) -> list[tuple[str, os.stat_result]]:
    """Every file under ``root`` the page keeps (no hidden folders, caches
    or renders), relative and with its stat."""
    found = []
    for folder, children, names in os.walk(root):
        children[:] = [child for child in children if not child.startswith(".") and child not in SKIPPED]
        for name in names:
            path = Path(folder) / name
            found.append((path.relative_to(root).as_posix(), path.stat()))
    return found


def zip_project(root: str | Path) -> bytes:
    """The project in ``root`` as a ZIP (what the page downloads)."""
    root = Path(root)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, _ in walk(root):
            archive.write(root / name, name)
    return buffer.getvalue()


def unzip_project(data: Any, root: str | Path) -> list[str]:
    """Unpack a project ZIP into ``root``; a ZIP holding one folder with
    the project in it is unpacked from inside that folder. Returns the
    files written, relative to ``root``."""
    root = Path(root)
    written = []
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        top = {name.split("/", 1)[0] for name in names}
        strip = len(top) == 1 and all("/" in name for name in names) and not any(name.startswith("__MACOSX") for name in names)
        for name in names:
            relative = name.split("/", 1)[1] if strip else name
            parts = Path(relative).parts
            if not parts or relative.startswith("/") or ".." in parts or any(part.startswith(".") or part in SKIPPED for part in parts):
                continue
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
            written.append(Path(*parts).as_posix())
    return written


__all__ = ["BrowserEditor", "unzip_project", "walk", "zip_project"]
