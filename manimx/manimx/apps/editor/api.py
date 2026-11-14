"""The editor's API: every request of the preview page, answered without HTTP.

    api = EditorApi(preview)
    answer = api.answer("GET", "/api/timeline")                 # Answer(200, "application/json", b"{...}")
    answer = api.answer("POST", "/api/clip", b'{"index": 0, "start": 2}')

The endpoints are listed in server.py. Two hosts call :meth:`EditorApi.answer`
(ADR-0003, a seam with two adapters):

* the HTTP server (server.py), for ``manimx ui``;
* the page itself (browser.py), where manimx runs in Pyodide and the
  page's ``fetch`` of ``/api/...`` is answered by Python in the page.

So the page has one way to ask, and neither host knows what an endpoint
does.

Besides the editing endpoints, the project's own files (the Code tab):

    GET  /api/status         CPU, memory and running tasks (the status bar)
    GET  /api/waveform?file=&from=&to=&n=  a sound file's peaks (a take)
    GET  /api/files          the project's text files the page may edit:
                             scene code, scene documents, scripts, manimx.json
    GET  /api/file?path=     one of them, as text
    POST /api/file/delete?path=   removes it
    POST /api/file/rename?path=   the body is its new path
    POST /api/file?path=     the body is its new text; a saved scene file
                             reloads like one saved in an editor

Decisions:

* **An answer is data** (:class:`Answer`: status, type, bytes, headers),
  so a host only copies it out; errors are answers too, never raised.
* **Paths stay inside the project.** A file is named relative to the
  project's root, must exist there or have an editable suffix, and may
  not be in a hidden folder (``.venv``, ``.manimx``).
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from ...project import PROJECT_FILE
from ...sources.document import DOCUMENT_SUFFIX
from .commands import EditError, parse

if TYPE_CHECKING:
    from .server import Preview

MAX_ASSET = 512 * 2**20
"""The largest sound file the page may upload."""
MAX_FILE = 4 * 2**20
"""The largest text file the Code tab may save."""
IMMUTABLE = "private, max-age=86400, immutable"
"""Cache-Control of a frame asked for by number at the version it shows."""
EDIT_ROUTES = (
    "/api/clip",
    "/api/clip/add",
    "/api/clip/remove",
    "/api/clip/split",
    "/api/clip/duplicate",
    "/api/audio/add",
    "/api/audio/remove",
    "/api/audio/edit",
    "/api/script",
    "/api/script/change",
    "/api/track",
    "/api/event",
    "/api/setting",
    "/api/undo",
    "/api/redo",
)
PROJECT_POSTS = ("/api/asset", "/api/file", "/api/file/delete", "/api/file/rename", "/api/render", "/api/render/cancel", "/api/script/take", "/api/script/find")
"""POSTs besides the edits: they need the project but are not undoable commands."""
FORMATS = {"jpeg": ("JPEG", "image/jpeg"), "png": ("PNG", "image/png"), "webp": ("WEBP", "image/webp")}
CODE_SUFFIXES = (".py", DOCUMENT_SUFFIX, ".txt", ".md", ".toml", ".json")
"""Files the Code tab lists and may write."""
SKIPPED_FOLDERS = {"__pycache__", "node_modules", "renders"}


@dataclass(frozen=True)
class Answer:
    """What a request is answered with."""

    status: int
    content_type: str
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    cache: bool | str = False
    """False: never kept; a string: its Cache-Control."""


class BadRequest(ValueError):
    pass


Query = dict[str, list[str]]


class EditorApi:
    """Answers the preview page's requests about ``preview`` (see the module docs)."""

    def __init__(self, preview: Preview) -> None:
        self.preview = preview
        self._get: dict[str, Callable[[Query], Answer]] = {
            "/api/timeline": self._timeline,
            "/api/frame": self._frame,
            "/api/labels": self._labels,
            "/api/thumbnail": self._thumbnail,
            "/api/waveform": self._waveform,
            "/api/clip/waveform": self._clip_waveform,
            "/api/settings": self._settings,
            "/api/scenes": self._scenes,
            "/api/scripts": self._scripts,
            "/api/sounds": self._sounds,
            "/api/audio": self._audio,
            "/api/render": self._render_status,
            "/api/render/video": self._render_video,
            "/api/files": self._files,
            "/api/file": self._file,
            "/api/status": self._status,
            "/look": self._look,
        }
        self._usage = ProcessUsage()

    def routes(self) -> set[str]:
        """Every path this API answers (GET or POST)."""
        return {*self._get, *EDIT_ROUTES, *PROJECT_POSTS}

    def handles(self, path: str) -> bool:
        """Whether ``path`` (no query) is this API's, not a static file."""
        return path.startswith("/api/") or path == "/look"

    def answer(self, method: str, target: str, body: bytes = b"") -> Answer:
        """The answer to ``method`` (GET or POST) of ``target`` (a path and query)."""
        url = urlparse(target)
        query = parse_qs(url.query)
        try:
            if method == "GET":
                route = self._get.get(url.path)
                if route is None:
                    return _json({"error": f"not found: {url.path}"}, HTTPStatus.NOT_FOUND)
                return route(query)
            if method == "POST":
                return self._post(url.path, query, body)
            return _json({"error": f"{method} is not answered"}, HTTPStatus.METHOD_NOT_ALLOWED)
        except (BadRequest, EditError) as error:
            return _json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:  # a scene that fails at this time: show it in the page
            return _json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    # -- POST ---------------------------------------------------------------

    def _post(self, route: str, query: Query, body: bytes) -> Answer:
        editor = self.preview.editor
        if route == "/api/asset" and editor is not None:
            if not 0 < len(body) <= MAX_ASSET:
                raise BadRequest(f"a sound file must be between 1 byte and {MAX_ASSET // 2**20} MB")
            return _json({"file": editor.save_asset(query.get("name", [""])[0], body)})
        if route == "/api/file" and editor is not None:
            return self._save_file(query, body)
        if route == "/api/file/delete" and editor is not None:
            path = self._path(query)
            if not path.is_file():
                raise BadRequest(f"no file {query['path'][0]}")
            path.unlink()
            self.preview.file_saved(path)
            return _json({"ok": True, **self.preview.versions()})
        if route == "/api/file/rename" and editor is not None:
            path, target = self._path(query), self._path({"path": [body.decode()]})
            if not path.is_file() or target.exists():
                raise BadRequest(f"cannot rename {query['path'][0]} to {body.decode()}")
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            self.preview.file_saved(path)
            self.preview.file_saved(target)
            return _json({"ok": True, **self.preview.versions()})
        if route in ("/api/render", "/api/render/cancel") and editor is not None:
            return self._render(route, _object(body))
        if route == "/api/script/take" and editor is not None:
            data = _object(body)
            scene, sections, file, offset = data.get("scene"), data.get("sections"), data.get("file"), data.get("offset", 0.0)
            if not (
                isinstance(scene, str) and isinstance(sections, list) and sections and all(isinstance(id, str) for id in sections)
                and isinstance(file, str) and isinstance(offset, (int, float))
            ):  # fmt: skip
                raise BadRequest('a take is {"scene", "sections": [...], "file", "offset"}')
            problem = editor.record_take(scene, sections, file, float(offset))
            return _json({"ok": True, **self.preview.versions(), "history": editor.history(), "problem": problem})
        if route == "/api/script/find" and editor is not None:
            data = _object(body)
            if not (isinstance(data.get("scene"), str) and isinstance(data.get("take"), str)):
                raise BadRequest('finding words takes {"scene", "take"}')
            problem = editor.find_words(data["scene"], data["take"])
            return _json({"ok": True, **self.preview.versions(), "history": editor.history(), "problem": problem})
        if route not in EDIT_ROUTES:
            return _json({"error": f"not found: {route}"}, HTTPStatus.NOT_FOUND)
        if editor is None:
            return _json({"error": "this preview cannot edit its project"}, HTTPStatus.FORBIDDEN)
        data = _object(body)
        match route:
            case "/api/undo":
                editor.undo()
            case "/api/redo":
                editor.redo()
            case _:
                gesture = data.pop("gesture", None)
                editor.run(parse(route, data), gesture if isinstance(gesture, str) else None)
        return _json({"ok": True, **self.preview.versions(), "history": editor.history()})

    def _render(self, route: str, body: dict[str, Any]) -> Answer:
        """POST /api/render {"start", "end", "stems"} starts a render, /api/render/cancel stops it."""
        job, editor = self.preview.render_job, self.preview.editor
        if job is None or editor is None:
            raise BadRequest("this preview cannot render")
        if route == "/api/render/cancel":
            job.cancel()
        else:
            start, end = body.get("start") or 0.0, body.get("end")
            if not isinstance(start, (int, float)) or not (end is None or isinstance(end, (int, float))):
                raise BadRequest("start and end are seconds")
            editor.save()  # the render reads manimx.json
            job.start(float(start), None if end is None else float(end), stems=body.get("stems") is True)
        return _json(job.status())

    # -- GET ----------------------------------------------------------------

    def _timeline(self, query: Query) -> Answer:
        return _json(self.preview.timeline_json())

    def _frame(self, query: Query) -> Answer:
        frame = _number(query, "f", int, required=False)
        time = None if frame is not None else _number(query, "t", float)
        width = _number(query, "w", int, required=False)
        asked = _number(query, "v", int, required=False)
        image_format = query.get("format", ["jpeg"])[0]
        if image_format not in FORMATS:
            raise BadRequest(f"unknown format {image_format!r}")
        body, version = self.preview.versioned_frame(time, width, image_format, frame)
        # A frame number at the version it shows is always the same image:
        # the browser keeps it. Anything else may change with the next edit.
        same_server = query.get("s", [None])[0] == self.preview.session
        cache = IMMUTABLE if frame is not None and asked == version and same_server else False
        return Answer(HTTPStatus.OK, FORMATS[image_format][1], body, {"X-Version": str(version)}, cache)

    def _waveform(self, query: Query) -> Answer:
        editor = self.preview.editor
        if editor is None:
            raise BadRequest("this preview has no audio clips")
        buckets = _number(query, "n", int)
        start, end = _number(query, "from", float), _number(query, "to", float)
        if "index" not in query and query.get("file"):  # a take, by its file
            return _json(editor.file_waveform(query["file"][0], start, end, buckets))
        return _json(editor.waveform(_number(query, "index", int), start, end, buckets))

    def _clip_waveform(self, query: Query) -> Answer:
        index, buckets = _number(query, "clip", int), _number(query, "n", int)
        peaks = self.preview.clip_waveform(index, buckets)
        if peaks is None:
            raise BadRequest(f"there is no clip {index}")
        return _json(peaks)

    def _thumbnail(self, query: Query) -> Answer:
        clip, scene, width = (_number(query, name, int) for name in ("clip", "scene", "w"))
        body = self.preview.thumbnail(clip, scene, _number(query, "at", float), width)
        if body is None:
            raise BadRequest(f"clip {clip} does not show scene {scene} (any more)")
        same_server = query.get("s", [None])[0] == self.preview.session
        return Answer(HTTPStatus.OK, "image/jpeg", body, cache=IMMUTABLE if same_server else False)

    def _labels(self, query: Query) -> Answer:
        return _json(self.preview.labels(_number(query, "t", float)))

    def _settings(self, query: Query) -> Answer:
        if self.preview.editor is None:
            return _json({"error": "this preview has no project settings"}, HTTPStatus.NOT_FOUND)
        return _json(self.preview.editor.settings())

    def _render_status(self, query: Query) -> Answer:
        if self.preview.render_job is None:
            raise BadRequest("this preview has no project to render")
        return _json(self.preview.render_job.status())

    def _render_video(self, query: Query) -> Answer:
        video = self.preview.render_job.video() if self.preview.render_job is not None else None
        if video is None:
            return _json({"error": "no finished render"}, HTTPStatus.NOT_FOUND)
        return Answer(HTTPStatus.OK, "video/mp4", video.read_bytes(), {"Content-Disposition": f'inline; filename="{video.name}"'})

    def _scenes(self, query: Query) -> Answer:
        return self._of_project(lambda editor: editor.scenes())

    def _sounds(self, query: Query) -> Answer:
        return self._of_project(lambda editor: editor.sounds())

    def _scripts(self, query: Query) -> Answer:
        return self._of_project(lambda editor: editor.scripts())

    def _of_project(self, read: Callable[[Any], Any]) -> Answer:
        if self.preview.editor is None:
            return _json({"error": "this preview has no project"}, HTTPStatus.NOT_FOUND)
        return _json(read(self.preview.editor))

    def _audio(self, query: Query) -> Answer:
        sound = self.preview.audio()
        if sound is None:
            return Answer(HTTPStatus.NO_CONTENT, "audio/wav", b"")
        return Answer(HTTPStatus.OK, "audio/wav", sound)

    def _status(self, query: Query) -> Answer:
        """For the status bar: this process's CPU and memory, and what it
        is working on (a render)."""
        tasks = []
        job = self.preview.render_job
        if job is not None:
            render = job.status()
            if render["state"] in ("preparing", "rendering", "cancelling"):
                tasks.append({"name": f"Render: {render['state']}", "done": render.get("done"), "total": render.get("total")})
        return _json({**self._usage.now(), "tasks": tasks})

    def _look(self, query: Query) -> Answer:
        from ...port.websocket import look

        return Answer(HTTPStatus.OK, "application/json", look(self.preview.port.service))

    # -- the project's files (the Code tab) ------------------------------------

    def _root(self) -> Path:
        if self.preview.editor is None:
            raise BadRequest("this preview has no project files")
        return self.preview.editor.root

    def _files(self, query: Query) -> Answer:
        return _json(project_files(self._root()))

    def _file(self, query: Query) -> Answer:
        path = self._path(query)
        if not path.is_file():
            return _json({"error": f"no file {query['path'][0]}"}, HTTPStatus.NOT_FOUND)
        return Answer(HTTPStatus.OK, "text/plain; charset=utf-8", path.read_bytes())

    def _save_file(self, query: Query, body: bytes) -> Answer:
        path = self._path(query)
        if len(body) > MAX_FILE:
            raise BadRequest(f"a file may have at most {MAX_FILE // 2**20} MB")
        try:
            text = body.decode()
        except UnicodeDecodeError:
            raise BadRequest("a file must be UTF-8 text") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self.preview.file_saved(path)
        return _json({"ok": True, **self.preview.versions()})

    def _path(self, query: Query) -> Path:
        root = self._root()
        name = query.get("path", [""])[0]
        parts = PurePosixPath(name).parts
        if not parts or name.startswith("/") or any(part in ("..", "") or part.startswith(".") or part in SKIPPED_FOLDERS for part in parts):
            raise BadRequest(f"not a file of the project: {name!r}")
        if not name.endswith(CODE_SUFFIXES):
            raise BadRequest(f"the Code tab edits {', '.join(CODE_SUFFIXES)} files, not {name!r}")
        return root.joinpath(*parts)


class ProcessUsage:
    """This process's CPU use since the last call (percent of one core)
    and resident memory (bytes); None where the system does not say (the
    page: Pyodide has no processes)."""

    def __init__(self) -> None:
        self._last = (time.monotonic(), time.process_time())

    def now(self) -> dict[str, float | int | None]:
        wall, cpu = time.monotonic(), time.process_time()
        last_wall, last_cpu = self._last
        self._last = (wall, cpu)
        page = sys.platform == "emscripten"
        percent = None if page or wall <= last_wall else 100 * (cpu - last_cpu) / (wall - last_wall)
        return {"cpu": percent, "memory": None if page else _resident_memory()}


def _resident_memory() -> int | None:
    try:  # Linux: resident pages, the second field
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # the peak, not now
            return peak if sys.platform == "darwin" else peak * 1024
        except ImportError:
            return None


def project_files(root: Path) -> list[str]:
    """The project's files the Code tab edits, relative to ``root``, sorted:
    manimx.json first, then the rest by path."""
    found = []
    for folder, children, names in os.walk(root):
        # Prune instead of filtering afterwards: a .venv holds thousands of files.
        children[:] = [child for child in children if not child.startswith(".") and child not in SKIPPED_FOLDERS]
        found.extend((Path(folder) / name).relative_to(root).as_posix() for name in names if name.endswith(CODE_SUFFIXES))
    return sorted(found, key=lambda name: (name != PROJECT_FILE, name))


def _json(data: Any, status: int = HTTPStatus.OK) -> Answer:
    return Answer(status, "application/json", json.dumps(data).encode())


def _object(body: bytes) -> dict[str, Any]:
    try:
        data = json.loads(body or b"{}")
    except json.JSONDecodeError as error:
        raise BadRequest(f"the body is not JSON: {error}") from None
    if not isinstance(data, dict):
        raise BadRequest("the body must be a JSON object")
    return data


def _number(query: Query, name: str, kind: type, required: bool = True) -> Any:
    values = query.get(name)
    if not values:
        if required:
            raise BadRequest(f"missing parameter {name!r}")
        return None
    try:
        return kind(values[0])
    except ValueError:
        raise BadRequest(f"parameter {name!r} must be a {kind.__name__}, got {values[0]!r}") from None


__all__ = ["EDIT_ROUTES", "PROJECT_POSTS", "Answer", "EditorApi", "project_files"]
