"""The preview server: a timeline shown in a browser page, frame by frame.

    server = PreviewServer(timeline, settings)
    server.serve_forever()          # http://127.0.0.1:<port>/

The page (``static/``) draws the timeline's clips and segments and lets
the user scrub through it. Everything it shows comes from three kinds of
request, answered by the standard library's HTTP server:

    GET /                    the page and its static files
    GET /api/timeline        duration, frame rate, size, clips (with their
                             nodes, signals and animations, see tracks.py),
                             segments
    GET /api/frame?t=&w=     the frame at time t, w pixels wide (JPEG; PNG
                             with &format=png, WebP with &format=webp)
    GET /api/frame?f=&v=&s=&w=  frame number f; the answer's X-Version
                             says which version it shows, and when that
                             is v (and s this server's session), the
                             browser may keep it (the same URL is always
                             the same image)
    GET /api/thumbnail?clip=&scene=&at=&s=&w=  clip alone at its scene's
                             playing time `at`, while it shows the scene
                             with that uid (kept by the browser)
    GET /api/labels?t=       the index of every path in its group at time
                             t, with its name and place (see labels.py)
    GET /api/audio           the timeline's sounds mixed, as WAV (204
                             without sounds), for playback in the page
    GET /port                a WebSocket on the editor's Service (service.py):
                             the frame at the playhead, as scene changes for
                             a page that draws (?draws=1) or as JPEG, and
                             Changed (version, picture, error) whenever the
                             timeline changes

With a project editor (editing.py, given by ``manimx ui``) the page
edits the project live: an edit changes the timeline the next frame
shows, and ``manimx.json`` is saved shortly after (see editing.py):

    GET  /api/settings       every setting, its value and limits
    GET  /api/scenes         the project's scenes (for the sidebar)
    POST /api/clip           {"index", and any of "start", "layer",
                             "cut", "speed", "events", "couple"}, or {"clips": [...]} of
                             those for clips moved together
    POST /api/clip/add       {"scene", "start", "layer", "cut", "speed"}: a
                             new clip, or {"clips": [...]} of those (paste)
    POST /api/clip/remove    {"indices": [...]}
    POST /api/clip/split     {"indices": [...], "time"}: each in two there
    POST /api/clip/duplicate {"indices": [...]}: a copy after each
    POST /api/event          {"name", "time"} (time null: remove it)
    POST /api/setting        {"path": [...], "value"}
    POST /api/audio/add      {"file", "start", "track", "cut", "volume"}: a
                             sound file of the project on an audio track
                             (or {"clips": [...]})
    POST /api/audio/remove   {"indices": [...]}
    POST /api/audio/edit     {"index", and any of "start", "track", "cut",
                             "volume"}, or {"clips": [...]} of those
    POST /api/track          {"kind": "scenes" or "audio", "index", and any
                             of "name", "hidden", "locked", "muted",
                             "solo", "volume"}
    GET  /api/sounds         the sound files in assets/audio/
    GET  /api/scripts        every scene's script (ADR-0004): text,
                             sections with script and audio words, takes,
                             the clips showing the scene
    POST /api/script         {"scene", "text"}: write a scene's script (new
                             or changed; sections keep their places), or
                             {"scene", "delete": true}
    POST /api/script/change  {"scene", "change", ...}: move_section,
                             resize_section, move_words, choose,
                             spread_words, fit_length, equal_gaps,
                             move_take, remove_take (commands.py)
    POST /api/script/take    {"scene", "sections", "file", "offset"}: a
                             take of those sections, recorded in one go
                             (uploaded first); Whisper finds their words
    POST /api/script/find    {"scene", "take"}: find a take's words again
    POST /api/asset?name=    the body is a sound file (dropped or recorded),
                             saved to assets/audio/; answers its "file"
    GET  /api/waveform?index=&from=&to=&n=  an audio clip's peaks
    GET  /api/clip/waveform?clip=&n=  a scene clip's own sounds' peaks
    POST /api/render         {"start", "end", "stems"}: render the video (saved
                             first; full quality, the chosen encoder) in
                             a process of its own; /api/render/cancel
    GET  /api/render         the render's state and progress (rendering.py)
    GET  /api/render/video   the last finished video
    POST /api/undo, /api/redo  undo or redo the last edit
    GET  /api/files, GET/POST /api/file?path=  the project's code (the
                             Code tab, see api.py)

The answers come from :class:`~.api.EditorApi`; this module only serves
them over HTTP (:class:`PreviewServer`). The page alone, without a
server, gets the same answers from Python in the page (browser.py), so
:class:`Preview`, the state behind them, knows no host.

Every edit is a command (commands.py) that can be undone; an edit may
carry a "gesture" id, and the steps of one drag (the same id) are undone
as one. Each answer gives the "history": what undo and redo would do.

The timeline can be replaced while serving (:meth:`PreviewServer.replace`,
used by reload.py when a scene file is saved); every replacement or
failed rebuild (:meth:`PreviewServer.report`) bumps the version, and the
page fetches the timeline again.

Two versions: ``version`` counts every change (the page fetches the
timeline and the sound again), ``picture`` only those that change the
frames, which the page keeps by it. Moving a sound, its volume or its
fades changes no frame, so the frames kept stay; when a sound's words
move a scene synced to them, the clips' timings change and so does the
picture.

Design decisions:

* **Plain HTTP, the browser asks.** Scrubbing needs no pushes from the
  server: the page asks for one frame at a time and, while a request is
  open, only remembers the newest time it wants next. So the server never
  works through a backlog of outdated times, and it needs nothing beyond
  the standard library. Live presentation and editing may want pushes
  later; the endpoints stay the same.
* **One renderer, one frame at a time.** ``ThreadingHTTPServer`` answers
  requests on threads, but the renderer (a
  :class:`~manimx.drivers.StillRenderer`) is not thread-safe, so every
  frame is rendered under one lock. Static files and the timeline
  are answered without it.
* **Preview settings.** Frames come from the project's render settings
  without motion blur, scaled to the requested width (at most the output
  width), so a frame costs one render. A frame like the one before is
  held by the renderer and not rendered again.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import mimetypes
import secrets
import threading
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from ...animation import mix, write_wav
from ...playback.timing import NEVER, Clip, Timeline
from ...port import Port
from ...port.port import Pictures
from ...renderer import RenderSamples
from .api import FORMATS, MAX_ASSET, Answer, EditorApi
from .editing import ProjectEditor, script_json
from .labels import index_labels
from .service import EditorService
from .tracks import clip_nodes

if TYPE_CHECKING:
    from ...drivers.offline import RenderSettings

MIN_WIDTH = 16
AUDIO_RATE = 24_000
"""Sample rate of the page's playback audio (half of a render's: smaller,
fine for previewing)."""
WAVEFORM_RATE = 8000
"""Samples a second the waveforms of scene clips' sounds are drawn from."""


class Preview:
    """The timeline the preview page shows and edits, its versions and its
    port, with no host: :class:`PreviewServer` serves it over HTTP, and
    browser.py answers the page's requests in the page (Pyodide).

    ``renderer`` draws frames and thumbnails (default: a native
    StillRenderer, made at the first frame); ``pictures`` is the port's
    picture adapter (default: JPEG from the native renderer; in the page,
    NoPictures, since the page draws). ``render`` says whether the page
    may render the video (a process of its own: not in the page).
    """

    def __init__(
        self,
        timeline: Timeline,
        settings: Any,
        title: str = "manimx",
        renderer: Any = None,
        editor: ProjectEditor | None = None,
        pictures: Pictures | None = None,
        render: bool = True,
    ) -> None:
        self.title = title
        self.session = secrets.token_hex(6)
        """Changes with every preview: the page puts it into the URLs of the
        images the browser may keep, since versions and uids start over."""
        self.editor = editor
        """Changes the project when the page edits it (None: read only)."""
        self.render_job = None
        """Renders the project's video for the page (with an editor)."""
        if editor is not None and render:
            from .rendering import RenderJob

            self.render_job = RenderJob(editor.root)
        if editor is not None:
            editor.attach(self)
        self._renderer = renderer
        self.lock = threading.RLock()
        """Held while rendering or replacing the timeline."""
        self.version = 0
        """Bumped by every replace(), change() and report()."""
        self.picture = 0
        """Bumped when the frames may change: every replace(), and a
        change() after which a clip is timed or drawn differently."""
        self.stream = 0
        """Bumped when the timeline is replaced (a reload): the views that
        draw start their Update stream anew. An edit keeps the stream, so
        they get only what changed (picture counts edits too)."""
        self.error: str | None = None
        """The last failed rebuild, until the next successful one."""
        self._audio: tuple[int, bytes | None] | None = None
        """The last mixed audio and the version it is of."""
        self.saved: Callable[[Path], None] | None = None
        """Called with a project file the page saved (the Code tab), so the
        host reloads what it changed (set by the host)."""
        self._use(timeline, settings)
        if pictures is None:
            from ...drivers.pictures import JpegPictures

            pictures = JpegPictures(keep=2)
        self.port = Port(EditorService(self), pictures)
        """The page's view of the frame at its playhead and of every change."""
        self.api = EditorApi(self)
        """Answers the page's requests (api.py)."""

    @property
    def renderer(self) -> Any:
        """Draws frames and thumbnails: a native StillRenderer unless given."""
        if self._renderer is None:
            from ...drivers.stills import StillRenderer

            self._renderer = StillRenderer()
        return self._renderer

    def file_saved(self, path: Path) -> None:
        """The page saved ``path`` (a project file): reload what it changed."""
        if self.saved is not None:
            self.saved(path)

    def close(self) -> None:
        """Stop a render running for the page."""
        if self.render_job is not None:
            self.render_job.cancel()

    def replace(self, timeline: Timeline, settings: RenderSettings | None = None) -> None:
        """Show ``timeline`` (and ``settings``) from now on; clears the error."""
        with self.lock:  # bumped inside: a frame's version always says what it shows
            self._use(timeline, settings or self.settings)
            self.picture += 1
            self.stream += 1
            self._bump(error=None)
        self._announce()

    def change(self, edit: Callable[[], None], fixed: bool = False) -> None:
        """Run ``edit`` on the timeline shown (between frames), then tell
        the page; ``fixed`` clears the error shown (a scene that failed
        was prepared again)."""
        with self.lock:
            before = self._picture_key()
            edit()
            if self._picture_key() != before:
                self.picture += 1
            self._bump(error=None if fixed else self.error)
        self._announce()

    def versions(self) -> dict[str, int]:
        """What the page keeps things by: ``version`` and ``picture``."""
        return {"version": self.version, "picture": self.picture}

    def _picture_key(self) -> tuple:
        """What the frames depend on besides the settings: each clip's
        scene, layer and timings (start, cut, speed and the events that
        bend it), and the hidden scene tracks."""
        timeline = self.timeline
        timeline.event_times()  # resolved
        clips = tuple((clip.uid, clip.scene.uid, clip.layer, tuple(None if timing is None else timing.key() for timing in clip.timings)) for clip in timeline.clips)
        return clips, tuple(sorted(layer for layer, track in timeline.scene_tracks.items() if track.hidden))

    def report(self, error: str) -> None:
        """A rebuild failed: keep showing the current timeline, tell the page."""
        with self.lock:
            self._bump(error=error)
        self._announce()

    @property
    def effects(self) -> tuple:
        """The settings' effects a single frame is rendered with (no RenderSamples)."""
        return self._effects

    def frame_views(self, time: float) -> Any:
        """The timeline's views at ``time`` (0 or later); hold :attr:`lock`."""
        return self._frame_at(max(float(time), 0.0))

    def _use(self, timeline: Timeline, settings: RenderSettings) -> None:
        self.timeline = timeline
        self.settings = settings
        self._frame_at = timeline.frame_at
        self._effects = tuple(effect for effect in settings.effects if not isinstance(effect, RenderSamples))

    def _bump(self, error: str | None) -> None:
        self.version += 1
        self.error = error

    def _announce(self) -> None:
        """Tell the page's views (outside :attr:`lock`, so a view's request
        never waits on the lock in the other order)."""
        self.port.update(lambda: None)

    def timeline_json(self) -> dict[str, Any]:
        """What the page draws: the timeline's length, clips and segments."""
        # The editor's lock is taken before this one when an edit runs: ask it first, not inside.
        history = self.editor.history() if self.editor is not None else None
        with self.lock:  # a Timeline resolves lazily: not while a frame renders
            return self._describe() | {"history": history}

    def _describe(self) -> dict[str, Any]:
        config = self.settings.config
        clips = list(self.timeline.clips)
        entries = self.editor.clips() if self.editor is not None else []
        if len(entries) != len(clips):
            entries = [None] * len(clips)  # not the project's timeline: nothing to edit
        known = self.timeline.event_times()
        fixed = self.timeline.events
        loaded = self.editor is not None and self.editor.project is not None  # else: the error says why not
        waited = sorted({segment.waits_for for clip in clips for segment in clip.scene.segments if segment.waits_for})
        return {
            "title": self.title,
            "version": self.version,
            "picture": self.picture,
            "error": self.error,
            "editable": self.editor is not None,
            # Rendering runs `manimx render` in a process of its own: not in a page.
            "can_render": self.editor is not None and self.render_job is not None,
            "session": self.session,
            "events": [{"name": name, "time": known.get(name), "fixed": name in fixed} for name in sorted({*waited, *fixed})],
            "duration": self.timeline.duration,
            "fps": self.settings.fps,
            "width": config.pixel_width,
            "height": config.pixel_height,
            "clips": [
                {
                    "name": clip.name,
                    "start": clip.start,
                    "end": None if clip.end == NEVER else clip.end,
                    "layer": clip.layer,
                    "scene": clip.scene.uid,
                    "length": clip.scene.playing_time,
                    "entry": entry,
                    "waits": _waits(clip, _seen(clip, known)),
                    "retimes": _retimes(clip, _seen(clip, known)),
                    "couplings": _couplings(clip),
                    "sounds": len(clip.placed_sounds()),
                    "nodes": clip_nodes(clip),
                }
                for clip, entry in zip(clips, entries, strict=True)
            ],
            "audio": self.editor.audio_clips() if loaded else [],
            "transcriber": _transcriber(),
            "voice": self.editor.voice() if loaded else None,
            "tracks": self.editor.tracks() if loaded else {"scenes": {}, "audio": {}},
            "said": [{"name": name, "time": time} for name, time in sorted(self.timeline.word_events().items(), key=lambda item: item[1])],
            "scripts": {clip.script.scene: script_json(clip.script) for clip in clips if clip.script is not None},
            "subtitles": [{"start": item.start, "end": item.end, "text": item.text} for item in self.timeline.subtitles()],
            "segments": [{"clip": clips.index(clip), "index": index, "start": start, "end": None if end == NEVER else end} for clip, index, start, end in self.timeline.segments()],
        }

    def audio(self) -> bytes | None:
        """The timeline's sounds as WAV (mixed once per version), or None
        without sounds."""
        with self.lock:
            if self._audio is not None and self._audio[0] == self.version:
                return self._audio[1]
            timeline = self.timeline
            if not timeline.audio_clips and not any(clip.placed_sounds() for clip in timeline.clips):
                self._audio = (self.version, None)
                return None
            samples = timeline.audio(0.0, timeline.duration, AUDIO_RATE)
            buffer = io.BytesIO()
            write_wav(buffer, samples, AUDIO_RATE)
            self._audio = (self.version, buffer.getvalue())
            return self._audio[1]

    def labels(self, time: float) -> list[dict[str, Any]]:
        """The index labels of the frame at ``time`` (see labels.py)."""
        with self.lock:
            time = max(float(time), 0.0)  # past the end: the background, nothing plays there
            return index_labels(self.timeline, time, self.settings.config.aspect_ratio)

    def frame(self, time: float, width: int | None = None, image_format: str = "jpeg") -> bytes:
        """The frame at ``time`` (0 or later; past the end, the background), ``width`` pixels
        wide (default and at most the output width), encoded.
        """
        return self.versioned_frame(time, width, image_format)[0]

    def versioned_frame(self, time: float | None, width: int | None = None, image_format: str = "jpeg", frame: int | None = None) -> tuple[bytes, int]:
        """:meth:`frame`, at ``time`` or at frame number ``frame``, and the
        version it shows (a frame is the same for the same version)."""
        if image_format not in FORMATS:
            raise ValueError(f"unknown image format {image_format!r}; use one of {', '.join(FORMATS)}")
        with self.lock:
            config = self.settings.config
            full_width, full_height = config.pixel_width, config.pixel_height
            width = full_width if width is None else max(MIN_WIDTH, min(int(width), full_width))
            height = max(1, round(width * full_height / full_width))
            version = self.picture
            time = frame / self.settings.fps if frame is not None else time
            time = max(float(time), 0.0)  # past the end: the background, nothing plays there
            frame_config = dataclasses.replace(config, pixel_width=width, pixel_height=height, time=time)
            pixels = self.renderer.render(self._frame_at, frame_config, self._effects)
        return _encode(pixels, image_format), version

    def clip_waveform(self, index: int, buckets: int) -> list[list[float]] | None:
        """The sounds of scene clip ``index`` (its scenes' play_sound
        calls) from its start to its end: the loudest and quietest sample
        in each of ``buckets`` slices, for drawing; None without the clip."""
        with self.lock:
            clips = self.timeline.clips
            if not 0 <= index < len(clips):
                return None
            clip = clips[index]
            end = clip.end if clip.end != NEVER else clip.start + clip.scene.playing_time
            samples = mix(clip.placed_sounds(), clip.start, end, WAVEFORM_RATE).mean(axis=1)
        buckets = max(1, min(int(buckets), 4000))
        edges = np.linspace(0, len(samples), buckets + 1).astype(int)
        return [[round(float(samples[a:b].min()), 3), round(float(samples[a:b].max()), 3)] if b > a else [0.0, 0.0] for a, b in zip(edges[:-1], edges[1:], strict=True)]

    def thumbnail_frame(self, clip: int, scene: int, at: float) -> tuple[Any, float] | None:
        """What a thumbnail shows, the same in every host: clip ``clip``
        alone at its scene's playing time ``at`` (clamped to it), as its
        frame and that time; None unless the clip still shows the prepared
        scene with uid ``scene``. Where a clip is placed does not change its
        thumbnails, so the page keeps them while clips move."""
        with self.lock:
            clips = self.timeline.clips
            if not 0 <= clip < len(clips) or clips[clip].scene.uid != scene:
                return None
            shown = clips[clip]
            at = min(max(float(at), 0.0), shown.scene.playing_time)
            return shown.scene.plan.frame_at(shown.scene.compiled_time_at(at), global_time=at, uid=shown.uid), at

    def thumbnail(self, clip: int, scene: int, at: float, width: int) -> bytes | None:
        """:meth:`thumbnail_frame` drawn ``width`` pixels wide (JPEG)."""
        shown = self.thumbnail_frame(clip, scene, at)
        if shown is None:
            return None
        frame, at = shown
        with self.lock:
            config = self.settings.config
            width = max(MIN_WIDTH, min(int(width), config.pixel_width))
            height = max(1, round(width * config.pixel_height / config.pixel_width))
            frame_config = dataclasses.replace(config, pixel_width=width, pixel_height=height, time=at)
            pixels = self.renderer.render(lambda _: (frame,), frame_config, ())
        return _encode(pixels, "jpeg")

def _encode(pixels: Any, image_format: str) -> bytes:
    pil_format, _ = FORMATS[image_format]
    if pil_format == "JPEG":
        # JPEG has no alpha: read RGB straight from the RGBA bytes, with
        # no second image for the convert.
        height, width = pixels.shape[:2]
        image = Image.frombuffer("RGB", (width, height), np.ascontiguousarray(pixels), "raw", "RGBX", 0, 1)
    else:
        image = Image.fromarray(pixels, "RGBA")
    buffer = io.BytesIO()
    image.save(buffer, pil_format, **({"quality": 85} if pil_format != "PNG" else {}))
    return buffer.getvalue()


class PreviewServer(Preview):
    """Serves a :class:`Preview` to the page over HTTP (see the module docs)."""

    def __init__(
        self,
        timeline: Timeline,
        settings: Any,
        title: str = "manimx",
        host: str = "127.0.0.1",
        port: int = 0,
        renderer: Any = None,
        editor: ProjectEditor | None = None,
    ) -> None:
        super().__init__(timeline, settings, title=title, renderer=renderer, editor=editor)
        self._httpd = ThreadingHTTPServer((host, port), partial(_Handler, preview=self))
        self._httpd.daemon_threads = True
        self._serving = False

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def serve_forever(self) -> None:
        self._serving = True
        try:
            self._httpd.serve_forever()
        finally:
            self._serving = False

    def start(self) -> threading.Thread:
        """Serve on a background thread (for tests and embedding)."""
        thread = threading.Thread(target=self.serve_forever, name="manimx preview", daemon=True)
        self._serving = True  # before the thread runs, so close() right after waits for it
        thread.start()
        return thread

    def close(self) -> None:
        """Stop serving (from another thread) and release the port; a render
        running for the page is stopped."""
        super().close()
        if self._serving:
            self._httpd.shutdown()  # waits for serve_forever to return
        self._httpd.server_close()


class _Handler(BaseHTTPRequestHandler):
    """Hands the page's requests to its preview's :class:`~.api.EditorApi`
    and serves the page's files.

    HTTP/1.1 keeps the browser's connection open between frames, and
    without Nagle's algorithm a response's last packet leaves at once
    instead of waiting for the previous one's acknowledgement.
    """

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def __init__(self, *args: Any, preview: PreviewServer, **kwargs: Any) -> None:
        self.preview = preview
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        path = urlparse(self.path).path
        if path == "/port":
            from ...port.websocket import upgrade

            upgrade(self, self.preview.port)
        elif self.preview.api.handles(path):
            self._answer(self.preview.api.answer("GET", self.path))
        else:
            self._static(path)

    def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_ASSET:
            self._answer(Answer(HTTPStatus.BAD_REQUEST, "application/json", b'{"error": "too large"}'))
            return
        self._answer(self.preview.api.answer("POST", self.path, self.rfile.read(length)))

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server's signature
        pass  # one request per scrub step: too many to print

    def _static(self, path: str) -> None:
        """The page's files from manimx/views/ and the WebAssembly package (pkg/)."""
        from ...port.websocket import view_file

        name = "index.html" if path in ("", "/") else path.lstrip("/")
        body = view_file(name) if "/" not in name or name.startswith("pkg/") else None
        if body is None:
            self._answer(Answer(HTTPStatus.NOT_FOUND, "application/json", f'{{"error": "not found: {path}"}}'.encode()))
            return
        content_type = "text/javascript" if name.endswith(".js") else mimetypes.guess_type(name)[0] or "application/octet-stream"
        if name.endswith(".wasm"):
            content_type = "application/wasm"
        self._answer(Answer(HTTPStatus.OK, content_type, body))

    def _answer(self, answer: Answer) -> None:
        self.send_response(answer.status)
        self.send_header("Content-Type", answer.content_type)
        self.send_header("Content-Length", str(len(answer.body)))
        if answer.cache is False:
            self.send_header("Cache-Control", "no-store")
        elif isinstance(answer.cache, str):
            self.send_header("Cache-Control", answer.cache)
        for name, value in answer.headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(answer.body)


def _waits(clip: Clip, known: dict[str, float]) -> list[dict[str, Any]]:
    """Every wait of ``clip`` inside its cut: the event, where the clip
    starts waiting (the end of the segment before, None if that is not
    placed) and the event's time (None while it never fires)."""
    waits = []
    previous_end: float | None = None
    for segment, timing in zip(clip.scene.segments, clip.timings, strict=True):
        if clip._compiled_range(segment) is None:
            continue
        if segment.waits_for:
            waits.append({"event": segment.waits_for, "from": previous_end, "time": known.get(segment.waits_for)})
        previous_end = None if timing is None else timing.end
    return waits


def _transcriber() -> bool:
    """Whether Whisper (the optional faster-whisper) can transcribe here."""
    return importlib.util.find_spec("faster_whisper") is not None


def _seen(clip: Clip, known: dict[str, float]) -> dict[str, float]:
    """The events ``clip`` sees: the timeline's, and its own at their global time."""
    start = clip.start
    return {**known, **{name: start + time for name, time in clip.own_events().items()}}


def _retimes(clip: Clip, seen: dict[str, float]) -> list[dict[str, Any]]:
    """Every retime of ``clip`` inside its cut: its event and that
    event's time (None while it is not known: the scene plays at its own
    pace there)."""
    retimes = []
    for segment in clip.scene.segments:
        compiled = clip._compiled_range(segment)
        for retime in segment.retimes:
            if compiled is not None and compiled[0] <= segment.offset + retime.time <= compiled[1]:
                retimes.append({"name": retime.name, "event": retime.name, "time": seen.get(retime.name)})
    return retimes


def _couplings(clip: Clip) -> dict[str, dict[str, Any]]:
    """How each of the clip's own events gets its time (the page shows it):
    ``{"time": seconds}`` fixed, ``{"word": [section, index], "by": "hand" or
    "name"}`` coupled to a script word."""
    found: dict[str, dict[str, Any]] = {name: {"time": time} for name, time in clip.fixed_events.items()}
    for name, word in clip.coupled_events.items():
        found.setdefault(name, {"word": list(word), "by": "hand"})
    if clip.script is not None and clip.couple_by_name:
        for name, word in clip.script.word_names().items():
            found.setdefault(name, {"word": list(word), "by": "name"})
    return found


__all__ = ["Preview", "PreviewServer"]
