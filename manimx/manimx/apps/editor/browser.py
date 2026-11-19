"""The editor in the page: the same Preview, API and port, hosted by Pyodide.

    editor = BrowserEditor("/project", post)        # by views/host.js, in Pyodide
    answer = editor.request("GET", "/api/timeline", b"")
        # {status, type, body, written, removed, decode, draw}
    editor.receive(text)                            # an up-message of the port's view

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
start, and after every request does what the answer says besides
answering (:meth:`BrowserEditor.request`): copy out the files written and
removed, decode the sounds written, draw a thumbnail. So what a route does
to files is known here, next to the routes, and views/host.js applies it
without reading URLs.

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
  after every POST), not by hooking every write, so a write anywhere in
  manimx (an asset, a script, manimx.json) is kept.
* **Sounds are decoded by the browser.** Sound.load decodes anything
  but plain WAV with ffmpeg, in a process; the page decodes the
  project's sound files with WebAudio before Python needs them
  (:func:`register_sound`, at the start and for every upload), and
  Sound.load reads those (:func:`decode_in_page`).
* **A ZIP is the way in and out** of browser storage (:func:`zip_project`,
  :func:`unzip_project`), with Python's zipfile: no JS library.
"""

from __future__ import annotations

import base64
from http import HTTPStatus
import dataclasses
import io
import os
from urllib.parse import parse_qs, urlparse
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ...animation.audio import Sound, use_decoder
from ...playback.timing import Timeline
from ...port.page import PageHost
from ...port.port import SceneStream, StreamKey
from ...port.port import NoPictures
from ...project import Project
from ...renderer.effects import encode_effects
from ...renderer.effects import RenderSamples
from ...renderer.samples import render_samples, sub_frames
from .api import Answer
from .editing import ProjectEditor
from .reload import ProjectReloader
from .server import Preview

SKIPPED = {"__pycache__", "renders", "node_modules"}
"""Folders never copied out of the page, besides hidden ones."""
SOUND_SUFFIXES = (".webm", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".flac", ".wav")
"""Sound files the page decodes for Python (WebAudio), since ffmpeg runs
in a process and the page has none."""

_decoded: dict[str, tuple[int, Sound]] = {}
"""Sounds the page decoded, by path: (file size when decoded, sound)."""


def decode_in_page(path: Path) -> Sound:
    """The decoder of Sound.load in the page: what the page decoded."""
    known = _decoded.get(str(Path(path).resolve()))
    if known is None or known[0] != Path(path).stat().st_size:
        raise RuntimeError(f"the page has not decoded {Path(path).name} (a sound format this browser cannot read?)")
    return known[1]


def register_sound(path: str, samples: Any, sample_rate: int) -> None:
    """A sound the page decoded: ``samples`` interleaved stereo float32
    (a Float32Array's bytes), for :func:`decode_in_page`."""
    data = samples.to_bytes() if hasattr(samples, "to_bytes") else bytes(samples)
    sound = Sound(np.frombuffer(data, "<f4").reshape(-1, 2), int(sample_rate))
    _decoded[str(Path(path).resolve())] = (Path(path).stat().st_size, sound)


def sound_files(root: str | Path) -> list[str]:
    """The project's sound files the page decodes, relative to ``root``."""
    return [name for name, _ in walk(Path(root)) if name.lower().endswith(SOUND_SUFFIXES)]


def preview_settings(project: Project) -> Any:
    """The project's render settings for previews (as ``manimx ui``)."""
    return project.render_settings(project.preview_settings())


class BrowserEditor:
    """The project in ``root`` (Pyodide's file system), edited in the page."""

    def __init__(self, root: str | Path, post: Callable[[str | bytes], None]) -> None:
        self.root = Path(root).resolve()
        use_decoder(decode_in_page)
        self.editor = ProjectEditor(self.root, preview_settings, save_delay=0)
        project = Project.load(self.root)
        self.preview = Preview(Timeline(), preview_settings(project), title=project.name, editor=self.editor, pictures=NoPictures(), render=False)
        self.reloader = ProjectReloader(self.preview, self.root, preview_settings, editor=self.editor)
        self.preview.saved = lambda path: self.reloader.check()
        self.reloader.reload()
        self._seen = self._snapshot()
        self.host = PageHost(None, post, port=self.preview.port)
        self._streams: dict[str, SceneStream] = {}
        """Per target the page draws itself (``thumbnail-<scene uid>``,
        ``export``), its stream of SceneUpdates (views/pagedraw.js)."""

    def request(self, method: str, target: str, body: Any = b"") -> dict[str, Any]:
        """The answer to the page's ``fetch`` of ``target``, and what the
        page does besides answering:

        * ``status``, ``type``, ``body``: the answer;
        * ``written``, ``removed``: files to copy to (remove from) the
          page's store, relative to the root (after a POST: what it changed);
        * ``decode``: sound files among them the page decodes for Python
          (:func:`register_sound`) before it answers, so the next edit can
          place them;
        * ``draw``: for a thumbnail, the frame the page draws and answers
          with as a JPEG (``target``, ``renders``, ``width``, ``height``,
          ``look``; views/pagedraw.js), else None. The page has no native
          renderer: the server draws it, the page itself."""
        if hasattr(body, "to_bytes"):  # a Uint8Array from the page
            body = body.to_bytes()
        body = bytes(body) if body is not None else b""
        url = urlparse(target)
        draw = None
        if method == "GET" and url.path == "/api/thumbnail":
            draw = self._thumbnail_draw(parse_qs(url.query))
            answer = Answer(HTTPStatus.OK, "image/jpeg", b"") if draw else Answer(HTTPStatus.BAD_REQUEST, "application/json", b'{"error": "the clip shows another scene now"}')
        else:
            answer = self.preview.api.answer(method, target, body)
        written, removed = self._changes() if method == "POST" else ([], [])
        return {
            "status": int(answer.status),
            "type": answer.content_type,
            "body": answer.body,
            "written": written,
            "removed": removed,
            "decode": [name for name in written if name.lower().endswith(SOUND_SUFFIXES)],
            "draw": draw,
        }

    def _thumbnail_draw(self, query: dict[str, list[str]]) -> dict[str, Any] | None:
        """What the page draws for ``/api/thumbnail?clip&scene&at&w``."""
        number = lambda name, default: float(query.get(name, [default])[0])  # noqa: E731
        scene = int(number("scene", -1))
        renders = self.thumbnail(int(number("clip", -1)), scene, number("at", 0))
        if renders is None:
            return None
        size = self.size()
        width = int(number("w", 128)) or 128
        return {
            "target": f"thumbnail-{scene}",
            "renders": renders,
            "width": width,
            "height": max(1, round(width * size["height"] / size["width"])),
            "look": self.preview_look(),
        }

    def receive(self, text: str) -> None:
        """An up-message of the page's port view (wire text)."""
        self.host.receive(text)

    def reconnect(self) -> None:
        """The page's view connected again: send it everything."""
        self.host.receive('{"type": "ViewOpened"}')

    def size(self) -> dict[str, int]:
        """The output's frame size in pixels: ``{"width", "height"}``."""
        config = self.preview.settings.config
        return {"width": config.pixel_width, "height": config.pixel_height}

    # -- what the page draws itself ------------------------------------------
    #
    # A page has no native renderer: it draws thumbnails and renders itself
    # (views/pagedraw.js), each a named target with a renderer that keeps
    # its scene. Python keeps each target's stream here, so a target gets
    # only what changed since its last frame; a frame is its renders, each
    # a weight and a SceneUpdate (several with motion blur,
    # renderer/samples.py).

    def preview_look(self) -> dict[str, Any]:
        """The look the preview's renderers are made with (as ``/look``)."""
        config = self.preview.settings.config
        return _look(config, self.preview.settings.effects)

    def forget(self, target: str) -> None:
        """The page gave target ``target`` up (its renderer is gone): its
        next frame starts a new stream."""
        self._streams.pop(target, None)

    def _renders(self, target: str, renders: list[tuple[float, list[tuple[Any, Any]]]]) -> list[tuple[float, bytes]]:
        """Each render of a frame of ``target``, as its weight and the next
        SceneUpdate of the target's stream."""
        stream = self._streams.setdefault(target, SceneStream())
        return [(weight, stream.update_seen(target, StreamKey(0, None), seen).to_bytes()) for weight, seen in renders]

    def thumbnail(self, clip: int, scene: int, at: float) -> list[tuple[float, bytes]] | None:
        """Clip ``clip`` alone at its scene's playing time ``at``: a frame of
        target ``thumbnail-<scene>`` (one renderer per scene, which keeps
        it, so a thumbnail sends only what changed since the last of that
        scene). None unless the clip still shows the prepared scene with
        uid ``scene``."""
        preview = self.preview
        shown = preview.thumbnail_frame(clip, scene, at)
        if shown is None:
            return None
        frame, at = shown
        with preview.lock:
            config = preview.settings.config
            shown_scenes = {f"thumbnail-{item.scene.uid}" for item in preview.timeline.clips}
        for gone in [name for name in self._streams if name.startswith("thumbnail-") and name not in shown_scenes]:
            del self._streams[gone]  # its scene changed: the page's renderer gets a new stream
        return self._renders(f"thumbnail-{scene}", sub_frames(RenderSamples(1), config, frame, at))

    # -- rendering in the page ------------------------------------------------
    #
    # A page has no native renderer and no processes, so `manimx render`
    # cannot run here. The page renders the video itself instead
    # (views/export.js): Python gives it, frame by frame, the timeline as
    # SceneUpdates in the project's full render settings, and the mixed
    # sound; the page draws them with its browser renderer and encodes them
    # into a file (WebCodecs), its frame sink.

    def export_start(self, start: float = 0.0, end: float | None = None) -> dict[str, Any]:
        """Begin a render of the timeline from ``start`` to ``end`` (default:
        its end): the output's size and rate, how many frames, and the look
        to create the renderer with (as ``/look``, from the project's own
        settings, not the preview's)."""
        project = Project.load(self.root)
        settings = dataclasses.replace(project.render_settings(), start=float(start), end=end)
        with self.preview.lock:
            timeline = self.preview.timeline
        times = settings.frame_times(timeline.duration)
        self._export = (timeline, settings, times)
        self.forget("export")
        config = settings.config
        return {
            "width": config.pixel_width,
            "height": config.pixel_height,
            "fps": settings.fps,
            "frames": len(times),
            "sample_rate": settings.sample_rate,
            "audio": settings.audio,
            "name": project.name,
            "look": _look(config, settings.effects),
        }

    def export_frame(self, index: int) -> list[tuple[float, bytes]]:
        """Frame ``index`` of the render begun by ``export_start``: each of
        its renders (several with motion blur, ``RenderSamples``), as its
        weight and the next SceneUpdate of the render's stream (output
        ``export``). The renders come from the rule every renderer shares
        (renderer/samples.py), so the page averages the same renders the
        native pipeline does."""
        timeline, settings, times = self._export
        return self._renders("export", sub_frames(render_samples(settings.effects), settings.config, timeline.frame_at, times[index]))

    def export_audio(self) -> bytes:
        """The render's sound: stereo float32 samples, interleaved, at the
        project's sample rate."""
        timeline, settings, times = self._export
        if not times:
            return b""
        end = times[-1] + 1 / settings.fps
        return np.ascontiguousarray(timeline.audio(times[0], end, settings.sample_rate), dtype=np.float32).tobytes()

    def check(self) -> bool:
        """Reload what files changed outside the API (an imported ZIP)."""
        return self.reloader.check()

    def _changes(self) -> tuple[list[str], list[str]]:
        """Files written and files removed since the last look, relative
        to the root."""
        now = self._snapshot()
        written = sorted(name for name, stamp in now.items() if self._seen.get(name) != stamp)
        removed = sorted(name for name in self._seen if name not in now)
        self._seen = now
        return written, removed

    def _snapshot(self) -> dict[str, tuple[int, int]]:
        return {name: (stat.st_mtime_ns, stat.st_size) for name, stat in walk(self.root)}


def _look(config: Any, effects: Any) -> dict[str, Any]:
    """What a page's renderer is made with: background, MSAA samples and
    the effects (``encode_effects``), as ``/look`` gives them."""
    return {
        "background": list(config.background_rgba),
        "samples": config.msaa_samples,
        "effects": base64.b64encode(encode_effects(tuple(effects))).decode(),
    }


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


__all__ = ["BrowserEditor", "decode_in_page", "register_sound", "sound_files", "unzip_project", "walk", "zip_project"]
