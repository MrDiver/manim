"""Projects: a folder of scenes plus ``manimx.json``, the project's state.

    my-video/
        manimx.json        render settings, the scene registry, the timeline
        pyproject.toml     depends on manimx
        scenes/            one module per scene (``manimx generate scene``)
        assets/            sounds, images
        renders/           output

``manimx.json`` is to a manimx project what ``angular.json`` is to an
Angular workspace: the CLI keeps it up to date (``generate`` registers a
scene and appends it to the timeline), and code and the coming web UI
edit the same :class:`Project` object and save it back. Section 8.3 of
the design doc: the object state is the source of truth, and the JSON
file is its snapshot. Scenes stay code; the project only references
them by module and class.

The timeline lists clips in order. A clip without a ``start`` begins
when the previous clip ends, so generated scenes simply play one after
another; an explicit ``start`` (seconds) places a clip anywhere, e.g. in
parallel with another one on a higher ``layer``. Below the clips, the
timeline's ``audio`` lists sound files on audio tracks (voice-overs,
music, recordings made in the preview), mixed into the video's sound.

What is said over a scene is its script (``scripts/<Scene>.txt``, see
manimx/voice/script.py and ADR-0004): its lines are sections placed from
the start of the scene's clip, its takes play under them. A clip's
``events`` are the scene's events for that clip: fixed at a second of the
clip (``{"intro": {"time": 1.5}}``) or coupled to a script word
(``{"square": {"word": ["s2", 3]}}``); with ``"couple": true`` (the
default) every other event a script word is named after follows that word.
"""

from __future__ import annotations

import difflib
import importlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .animation.audio import Sound
from .animation.scene import PreparedScene, Scene
from .playback.takes import TAKES_FOLDER, SceneTakes, TakeMismatch, render_take
from .playback.timing import NEVER, AudioClip, Clip, Timeline, Track
from .settings import (
    OutputSettings,
    PerformanceSettings,
    Settings,
    SettingsError,
    UnknownSetting,
)
from .settings import from_json as settings_from_json
from .settings import schema as settings_schema
from .settings import to_json as settings_to_json
from .voice.script import SCRIPTS_FOLDER, Script, script_scenes

if TYPE_CHECKING:
    from .playback.presentation import Presentation

PROJECT_FILE = "manimx.json"
SCHEMA_FILE = ".manimx/project.schema.json"
FORMAT_VERSION = 3
"""Version of the manimx.json format; bumped (with a migration) on breaking changes."""
SECTIONS = [item.name for item in fields(Settings)]
"""The settings sections at the top level of manimx.json."""


class ProjectError(Exception):
    """A project that cannot be found, read or built."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class SceneError(ProjectError):
    """Scene code raised while the scene was being prepared (the cause)."""

    def __init__(self, scene: str, stage: str = "being prepared") -> None:
        super().__init__(f"{scene} failed while it was {stage}")
        self.scene = scene


@dataclass
class SceneEntry:
    module: str
    """Module path inside the project, e.g. ``scenes.intro`` (empty for a
    scene document)."""
    cls: str
    """Scene class name."""
    document: str | None = None
    """A scene document (manimx.sources.document) instead of code: its
    path inside the project, e.g. ``scenes/title.scene.json``."""


@dataclass
class ClipEntry:
    scene: str
    start: float | None = None
    """Seconds; None: when the previous clip ends."""
    name: str | None = None
    layer: int = 0
    cut: tuple[float | None, float | None] | None = None
    """In and out points in the scene's playing time."""
    speed: float = 1.0
    """How fast the clip plays: 2 is twice as fast, 0.5 slow motion."""
    events: dict[str, float | tuple[str, int]] = field(default_factory=dict)
    """The scene's events on this clip: seconds from the clip's start
    (fixed), or a script word (section id, word index) it is coupled to."""
    couple: bool = True
    """Couple every other event to the script word named like it."""


@dataclass
class AudioEntry:
    """A sound file on the timeline's audio tracks (music, a recorded
    talk). A scene's voice-over is its script's takes (ADR-0004)."""

    file: str
    """Path inside the project, e.g. assets/audio/music.wav."""
    start: float = 0.0
    track: int = 0
    cut: tuple[float | None, float | None] | None = None
    """In and out points in the file's seconds."""
    volume: float = 1.0
    fade_in: float = 0.0
    """Seconds over which it rises from silence at its start."""
    fade_out: float = 0.0
    """Seconds over which it falls to silence at its end."""


@dataclass(eq=False)
class Project:
    root: Path
    name: str
    settings: Settings = field(default_factory=Settings)
    scenes: dict[str, SceneEntry] = field(default_factory=dict)
    presentations: dict[str, SceneEntry] = field(default_factory=dict)
    """Presentation registry: name -> module and class. A deck is not a
    clip on the timeline; its slides are the project's scenes."""
    timeline: list[ClipEntry] = field(default_factory=list)
    events: dict[str, float] = field(default_factory=dict)
    """Event times set by hand for the whole timeline (a click); a clip's own are in its entry."""
    audio: list[AudioEntry] = field(default_factory=list)
    scene_tracks: dict[int, Track] = field(default_factory=dict)
    """Names, visibility, mute, solo and volume of the scene tracks (layers) that have them."""
    audio_tracks: dict[int, Track] = field(default_factory=dict)
    """The same of the audio tracks."""
    _sounds: dict[Path, tuple[int, Sound]] = field(default_factory=dict, init=False, repr=False)
    """Sound files read, with their modification time: read again when changed."""
    _scripts: dict[str, tuple[tuple[int | None, int | None], Script]] = field(default_factory=dict, init=False, repr=False)
    """Scripts read, by scene, with the modification times of their two files."""

    @property
    def output(self) -> OutputSettings:
        return self.settings.output

    @property
    def performance(self) -> PerformanceSettings:
        return self.settings.performance

    # -- files ------------------------------------------------------------------

    @classmethod
    def find(cls, start: str | Path = ".") -> Project:
        """The project containing ``start`` (searching parent folders, like
        git and the Angular CLI)."""
        directory = Path(start).resolve()
        for candidate in (directory, *directory.parents):
            if (candidate / PROJECT_FILE).is_file():
                return cls.load(candidate)
        raise ProjectError(f"no {PROJECT_FILE} in {directory} or any parent folder", hint="create a project with `manimx new`")

    @classmethod
    def load(cls, root: str | Path) -> Project:
        root = Path(root).resolve()
        try:
            data = json.loads((root / PROJECT_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProjectError(f"cannot read {root / PROJECT_FILE}: {error}") from error
        while isinstance(data, dict) and data.get("format") in _MIGRATIONS:
            data = _MIGRATIONS[data["format"]](data)
        if not isinstance(data, dict) or data.get("format") != FORMAT_VERSION:
            found = data.get("format") if isinstance(data, dict) else None
            raise ProjectError(f"{PROJECT_FILE} has format {found}, this manimx reads format {FORMAT_VERSION}")
        _check_keys(data, ["$schema", "format", "name", *SECTIONS, "scenes", "presentations", "timeline"], "")
        if not isinstance(data.get("name"), str):
            raise ProjectError(f'invalid {PROJECT_FILE}: "name" must be a string')
        timeline = data.get("timeline", {})
        _check_keys(timeline, ["clips", "events", "audio", "tracks"], "timeline")
        try:
            settings = settings_from_json({key: data[key] for key in SECTIONS if key in data})
        except UnknownSetting as error:
            hint = f'did you mean "{error.close}"?' if error.close else f"known here: {', '.join(error.known)}"
            raise ProjectError(f"{error} in {PROJECT_FILE}", hint=hint) from None
        except SettingsError as error:
            raise ProjectError(str(error)) from None
        try:
            scenes = {}
            for name, entry in data.get("scenes", {}).items():
                _check_keys(entry, ["module", "class", "document"], f"scenes.{name}")
                if "document" in entry:
                    scenes[name] = SceneEntry("", name, document=entry["document"])
                else:
                    scenes[name] = SceneEntry(entry["module"], entry.get("class", name))
            presentations = {}
            for name, entry in data.get("presentations", {}).items():
                _check_keys(entry, ["module", "class"], f"presentations.{name}")
                presentations[name] = SceneEntry(entry["module"], entry.get("class", name))
            clips = []
            for index, entry in enumerate(timeline.get("clips", [])):
                _check_keys(entry, ["scene", "start", "name", "layer", "cut", "speed", "events", "couple"], f"timeline.clips[{index}]")
                clips.append(_clip_entry(entry))
            events = {name: float(time) for name, time in timeline.get("events", {}).items()}
            audio = []
            for index, entry in enumerate(timeline.get("audio", [])):
                _check_keys(entry, ["file", "start", "track", "cut", "volume", "fade_in", "fade_out"], f"timeline.audio[{index}]")
                audio.append(_audio_entry(entry))
            tracks = timeline.get("tracks", {})
            _check_keys(tracks, ["scenes", "audio"], "timeline.tracks")
            scene_tracks = {int(index): _track(data, f"timeline.tracks.scenes.{index}") for index, data in tracks.get("scenes", {}).items()}
            audio_tracks = {int(index): _track(data, f"timeline.tracks.audio.{index}") for index, data in tracks.get("audio", {}).items()}
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ProjectError(f"invalid {PROJECT_FILE}: {error}") from error
        return cls(
            root=root, name=data["name"], settings=settings, scenes=scenes, presentations=presentations, timeline=clips, events=events, audio=audio,
            scene_tracks=scene_tracks, audio_tracks=audio_tracks,
        )  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        return {
            "$schema": f"./{SCHEMA_FILE}",
            "format": FORMAT_VERSION,
            "name": self.name,
            **settings_to_json(self.settings),
            "scenes": {name: {"document": entry.document} if entry.document else {"module": entry.module, "class": entry.cls} for name, entry in self.scenes.items()},
            **({"presentations": {name: {"module": e.module, "class": e.cls} for name, e in self.presentations.items()}} if self.presentations else {}),
            "timeline": {
                "clips": [_clip_json(entry) for entry in self.timeline],
                "events": dict(self.events),
                **({"audio": [_audio_json(entry) for entry in self.audio]} if self.audio else {}),
                **({"tracks": tracks} if (tracks := _tracks_json(self.scene_tracks, self.audio_tracks)) else {}),
            },
        }

    def save(self) -> None:
        """Write manimx.json, and the schema editors use to check it."""
        text = json.dumps(self.to_json(), indent=2) + "\n"
        (self.root / PROJECT_FILE).write_text(text, encoding="utf-8")
        schema = self.root / SCHEMA_FILE
        schema.parent.mkdir(parents=True, exist_ok=True)
        schema.write_text(json.dumps(project_schema(), indent=2) + "\n", encoding="utf-8")

    # -- rendering --------------------------------------------------------------

    def render_settings(self, settings: Settings | None = None) -> Any:
        """Driver settings from the project's settings (or replacements).
        Each scene renders through its own camera (``Scene.camera``)."""
        from .drivers import RenderSettings

        settings = settings or self.settings
        output = settings.output
        return RenderSettings(
            settings.render_config(),
            fps=output.fps,
            effects=settings.effects_chain(),
            in_flight=settings.performance.frames_in_flight,
            sample_rate=output.sample_rate,
            audio=output.audio,
        )

    def preview_settings(self) -> Settings:
        """The project's settings as live views render them: one render
        per frame, no motion blur, PCF shadows, no audio."""
        import copy

        chosen = copy.deepcopy(self.settings)
        chosen.output.samples = 1
        chosen.effects.motion_blur.enabled = False
        chosen.effects.shadows.method = "pcf"
        chosen.output.audio = False
        return chosen

    # -- editing ----------------------------------------------------------------

    def add_scene(self, name: str, module: str, cls: str | None = None, on_timeline: bool = True, document: str | None = None) -> None:
        """Register scene ``name``: ``cls`` of ``module``, or a scene
        ``document`` (its path inside the project) instead of code."""
        if name in self.scenes or name in self.presentations:
            kind = "scene" if name in self.scenes else "presentation"
            raise ProjectError(f"the project already has a {kind} named {name!r}", hint="pick another name")
        self.scenes[name] = SceneEntry(module, cls or name, document)
        if on_timeline:
            self.timeline.append(ClipEntry(name))

    def add_presentation(self, name: str, module: str, cls: str | None = None) -> None:
        if name in self.presentations or name in self.scenes:
            kind = "presentation" if name in self.presentations else "scene"
            raise ProjectError(f"the project already has a {kind} named {name!r}", hint="pick another name")
        self.presentations[name] = SceneEntry(module, cls or name)

    def remove_scene(self, name: str) -> SceneEntry:
        """Unregister a scene and take its clips off the timeline."""
        self._check_scene(name)
        self.timeline = [clip for clip in self.timeline if clip.scene != name]
        return self.scenes.pop(name)

    # -- building ---------------------------------------------------------------

    def scene_class(self, name: str) -> type[Scene]:
        entry = self._check_scene(name)
        if entry.document:
            from .sources import SceneDocument

            try:
                scene = SceneDocument.load(self.root / entry.document).scene_class()
            except (OSError, ValueError, KeyError) as error:
                raise SceneError(name, "read") from error
            scene.document_path = self.root / entry.document  # type: ignore[attr-defined]  # where its keys are saved
            return scene
        try:
            module = self._import(entry.module)
        except ProjectError:
            raise
        except Exception as error:  # a syntax error or a failing import in the scene's module
            raise SceneError(name, "imported") from error
        scene = getattr(module, entry.cls, None)
        if not (isinstance(scene, type) and issubclass(scene, Scene)):
            raise ProjectError(f"{entry.module}.{entry.cls} is not a Scene class")
        return scene

    def presentation_class(self, name: str) -> type[Presentation]:
        """The registered Presentation ``name``, imported from the project."""
        from .playback.presentation import Presentation

        entry = self.presentations.get(name)
        if entry is None:
            close = difflib.get_close_matches(name, self.presentations, n=1)
            known = ", ".join(self.presentations) or "none yet"
            hint = f"did you mean {close[0]!r}? (known: {known})" if close else f"known: {known}; create one with `manimx generate presentation {name}`"
            raise ProjectError(f"the project has no presentation named {name!r}", hint=hint)
        try:
            module = self._import(entry.module)
        except ProjectError:
            raise
        except Exception as error:
            raise SceneError(name, "imported") from error
        deck = getattr(module, entry.cls, None)
        if not (isinstance(deck, type) and issubclass(deck, Presentation)):
            raise ProjectError(f"{entry.module}.{entry.cls} is not a Presentation class")
        return deck

    def presentation_timeline(self, name: str) -> Timeline:
        """Presentation ``name`` as a video's timeline: its slides one after
        another, each click waiting its ``offline`` seconds (``offline_timeline``)."""
        from .playback.presentation import offline_timeline

        deck = self.presentation_class(name)
        try:
            return offline_timeline(deck)
        except Exception as error:
            raise SceneError(name) from error

    def import_module(self, module: str) -> Any:
        """``module`` imported with the project's folder first on the path."""
        return self._import(module)

    def prepare(self, name: str) -> PreparedScene:
        """Scene ``name`` compiled; with its chosen input take (takes/<name>.json) replayed."""
        scene = self.scene_class(name)
        take = SceneTakes.load(self.root, name).take()
        try:
            return scene().prepare() if take is None else render_take(scene, take).prepared
        except TakeMismatch as error:
            raise ProjectError(str(error), hint=f"choose another take in {TAKES_FOLDER}/{name}.json") from None
        except Exception as error:
            raise SceneError(name) from error

    def module_file(self, name: str) -> Path | None:
        """The file of scene ``name``'s module, if it is the project's own."""
        entry = self._check_scene(name)
        if entry.document:
            document = self.root / entry.document
            return document.resolve() if document.is_file() else None
        base = self.root / Path(*entry.module.split("."))
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate.resolve()
        return None

    def _check_scene(self, name: str) -> SceneEntry:
        entry = self.scenes.get(name)
        if entry is None:
            close = difflib.get_close_matches(name, self.scenes, n=1)
            hint = f"did you mean {close[0]!r}?" if close else f"create it with `manimx generate scene {name}`"
            raise ProjectError(f"the project has no scene named {name!r}", hint=hint)
        return entry

    def build_timeline(
        self,
        progress: Callable[[ClipEntry], None] | None = None,
        prepare: Callable[[int, ClipEntry], PreparedScene] | None = None,
    ) -> Timeline:
        """The live timeline: every clip of ``manimx.json``, prepared and
        placed. ``progress`` is called before each clip is prepared;
        ``prepare(index, entry)`` gives clip ``index``'s prepared scene
        (default: prepare it now; the preview reuses scenes whose files did
        not change)."""
        # The audio first: its marks are events, which decide where clips end.
        timeline = Timeline(
            audio_clips=[self.audio_clip(entry) for entry in self.audio], events=dict(self.events),
            scene_tracks=dict(self.scene_tracks), audio_tracks=dict(self.audio_tracks),
        )  # fmt: skip
        previous_end = 0.0
        used: set[str] = set()
        previous_name = ""
        for index, entry in enumerate(self.timeline):
            if progress is not None:
                progress(entry)
            if entry.start is None and previous_end == NEVER:
                raise ProjectError(
                    f"clip {previous_name!r} waits for an event that never fires, so the next clip has no start",
                    hint="give the next clip an explicit start, or set the event's time under \"events\" in manimx.json",
                )
            start = previous_end if entry.start is None else entry.start
            scene = self.prepare(entry.scene) if prepare is None else prepare(index, entry)
            clip = timeline.add(scene, start=start, name=_unique(entry.name or entry.scene, used), layer=entry.layer)
            if entry.cut is not None:
                clip.cut(*entry.cut)
            if entry.speed != 1.0:
                clip.set_speed(entry.speed)
            self.voice(clip, entry)
            previous_end, previous_name = clip.end, clip.name
        return timeline

    def sound(self, file: str) -> Sound:
        """The sound file ``file`` (inside the project), read once while it is unchanged."""
        path = (self.root / file).resolve()
        if not path.is_relative_to(self.root):
            raise ProjectError(f"{file} is outside the project")
        try:
            mtime = path.stat().st_mtime_ns
        except OSError as error:
            raise ProjectError(f"cannot read the sound {file}: {error}") from None
        known = self._sounds.get(path)
        if known is None or known[0] != mtime:
            known = self._sounds[path] = (mtime, Sound.load(path))
        return known[1]

    def audio_clip(self, entry: AudioEntry) -> AudioClip:
        """The timeline's audio clip for ``entry``."""
        cut_in, cut_out = entry.cut or (None, None)
        return AudioClip(
            self.sound(entry.file), entry.start, entry.track, cut_in, cut_out, entry.volume, Path(entry.file).stem,
            fade_in=entry.fade_in, fade_out=entry.fade_out,
        )  # fmt: skip

    def voice(self, clip: Clip, entry: ClipEntry) -> None:
        """Give ``clip`` its scene's script, its takes' sounds and the
        clip's events (ADR-0004)."""
        script = self.script(entry.scene)
        sounds = {take.id: self.sound(take.file) for take in script.takes} if script is not None else {}
        fixed = {name: value for name, value in entry.events.items() if isinstance(value, float)}
        coupled = {name: value for name, value in entry.events.items() if isinstance(value, tuple)}
        clip.set_script(script, sounds)
        clip.set_events(fixed, coupled, entry.couple)

    @property
    def scripts_folder(self) -> Path:
        return self.root / SCRIPTS_FOLDER

    def script_scenes(self) -> list[str]:
        """The scenes that have a script."""
        return script_scenes(self.scripts_folder)

    def script(self, scene: str) -> Script | None:
        """Scene ``scene``'s script (scripts/<scene>.txt), None if it has
        none; read once while its files are unchanged."""
        folder = self.scripts_folder
        stamps = tuple(_mtime(folder / f"{scene}.{suffix}") for suffix in ("txt", "json"))
        if stamps[0] is None:
            return None
        known = self._scripts.get(scene)
        if known is None or known[0] != stamps:
            try:
                known = self._scripts[scene] = (stamps, Script.load(folder, scene))  # type: ignore[assignment]
            except (OSError, ValueError) as error:
                raise ProjectError(str(error)) from None
        return known[1]

    def save_script(self, script: Script) -> None:
        """Write ``script``'s text and places."""
        script.save(self.scripts_folder)
        folder = self.scripts_folder
        self._scripts[script.scene] = (tuple(_mtime(folder / f"{script.scene}.{suffix}") for suffix in ("txt", "json")), script)  # type: ignore[assignment]

    def delete_script(self, scene: str) -> None:
        """Remove scene ``scene``'s script files (its takes stay in assets/audio/)."""
        for suffix in ("txt", "json"):
            (self.scripts_folder / f"{scene}.{suffix}").unlink(missing_ok=True)
        self._scripts.pop(scene, None)

    def source(self, scene: str | None = None) -> ProjectSource:
        """What the render driver renders: the timeline, or one scene."""
        if scene is not None:
            self.scene_class(scene)  # fail early, before worker processes start
        return ProjectSource(str(self.root), scene)

    def unload_modules(self) -> list[str]:
        """Forget every imported module that lives in the project's folder,
        so the next build imports the scenes as they are on disk now (after
        an edit). Returns the names of the modules forgotten.
        """
        mine = [name for name, module in list(sys.modules.items()) if self._owns(getattr(module, "__file__", None))]
        for name in mine:
            del sys.modules[name]
        importlib.invalidate_caches()
        return mine

    def _owns(self, location: str | None) -> bool:
        """Whether a module file is the project's own code: inside its
        folder, but not in a hidden folder (a .venv) or site-packages."""
        if not location:
            return False
        path = Path(location).resolve()
        if not path.is_relative_to(self.root):
            return False
        parts = path.relative_to(self.root).parts[:-1]
        return not any(part.startswith(".") or part == "site-packages" for part in parts)

    def _import(self, module: str) -> Any:
        root = str(self.root)
        top = module.partition(".")[0]
        loaded = sys.modules.get(top)
        location = getattr(loaded, "__file__", None)
        if loaded is not None and not (location and Path(location).resolve().is_relative_to(self.root)):
            # Another project's package of the same name (e.g. "scenes").
            for name in [name for name in sys.modules if name == top or name.startswith(top + ".")]:
                del sys.modules[name]
        # First on the path, also when it is there already: a project loaded
        # in between put its own folder in front.
        if root in sys.path:
            sys.path.remove(root)
        sys.path.insert(0, root)
        importlib.invalidate_caches()
        try:
            return importlib.import_module(module)
        except ImportError as error:
            raise ProjectError(f"cannot import {module}: {error}", hint=f"is it a module inside {root}?") from error


@dataclass(frozen=True)
class ProjectSource:
    """A picklable render source: worker processes load the project again."""

    root: str
    scene: str | None = None

    def __call__(self) -> Timeline | PreparedScene:
        project = Project.load(self.root)
        return project.build_timeline() if self.scene is None else project.prepare(self.scene)


def _mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _unique(name: str, used: set[str]) -> str:
    candidate, number = name, 2
    while candidate in used:
        candidate, number = f"{name}-{number}", number + 1
    used.add(candidate)
    return candidate


def _check_keys(data: Any, allowed: list[str], where: str) -> None:
    """Reject unknown keys: a typo must not silently fall back to a default."""
    if not isinstance(data, dict):
        raise ProjectError(f'invalid {PROJECT_FILE}: "{where}" must be an object')
    for key in data:
        if key not in allowed:
            close = difflib.get_close_matches(key, allowed, n=1)
            place = f"{where}.{key}" if where else key
            raise ProjectError(
                f'unknown setting "{place}" in {PROJECT_FILE}',
                hint=f'did you mean "{close[0]}"?' if close else f"known here: {', '.join(allowed)}",
            )


def _from_format_1(data: dict[str, Any]) -> dict[str, Any]:
    """Format 1 had the motion blur samples in "output" and a "camera"
    section (cameras now belong to scenes)."""
    data = {key: value for key, value in data.items() if key != "camera"}
    output = data.get("output")
    if isinstance(output, dict) and isinstance(output.get("motion_blur"), int):
        output = dict(output)
        samples = output.pop("motion_blur")
        data["output"] = output
        data["effects"] = {"motion_blur": {"enabled": samples > 1, "samples": max(samples, 1)}}
    return {**data, "format": 2}


def _from_format_2(data: dict[str, Any]) -> dict[str, Any]:
    """Format 2 had the renders per frame in "effects.motion_blur.samples",
    used only with motion blur on; they are "output.samples" now."""
    effects = data.get("effects")
    blur = effects.get("motion_blur") if isinstance(effects, dict) else None
    if isinstance(blur, dict) and "samples" in blur:
        blur = dict(blur)
        samples = blur.pop("samples")
        data = {**data, "effects": {**effects, "motion_blur": blur}}
        if blur.get("enabled") and isinstance(samples, int):
            output = data.get("output")
            data["output"] = {**(output if isinstance(output, dict) else {}), "samples": samples}
    return {**data, "format": 3}


_MIGRATIONS = {1: _from_format_1, 2: _from_format_2}
"""Format version -> function turning it into the next one."""


def project_schema() -> dict[str, Any]:
    """JSON Schema of manimx.json, generated from the settings dataclasses,
    so editors complete and check the file (like angular.json)."""
    number_or_null = {"type": ["number", "null"]}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "manimx project",
        "type": "object",
        "required": ["format", "name"],
        "additionalProperties": False,
        "properties": {
            "$schema": {"type": "string"},
            "format": {"const": FORMAT_VERSION, "description": "Version of this file format."},
            "name": {"type": "string", "description": "Project name; also the default video name."},
            **settings_schema()["properties"],
            "scenes": {
                "type": "object",
                "description": "Scene registry: name -> module and class (manimx generate scene adds entries).",
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "module": {"type": "string", "description": "Module inside the project, e.g. scenes.intro."},
                        "class": {"type": "string", "description": "Scene class (default: the scene's name)."},
                        "document": {"type": "string", "description": "A scene document instead of code, e.g. scenes/title.scene.json."},
                    },
                    "oneOf": [{"required": ["module"]}, {"required": ["document"]}],
                },
            },
            "presentations": {
                "type": "object",
                "description": "Presentation registry: name -> module and class (manimx generate presentation adds entries).",
                "additionalProperties": {
                    "type": "object",
                    "required": ["module"],
                    "additionalProperties": False,
                    "properties": {
                        "module": {"type": "string", "description": "Module inside the project, e.g. scenes.talk."},
                        "class": {"type": "string", "description": "Presentation class (default: the presentation's name)."},
                    },
                },
            },
            "timeline": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "clips": {
                        "type": "array",
                        "description": "Clips in order; a clip without start begins when the previous one ends.",
                        "items": {
                            "type": "object",
                            "required": ["scene"],
                            "additionalProperties": False,
                            "properties": {
                                "scene": {"type": "string", "description": "A name from scenes."},
                                "start": {"type": "number", "description": "Start in seconds (default: after the previous clip)."},
                                "name": {"type": "string", "description": "Clip name (default: the scene's name)."},
                                "layer": {"type": "integer", "description": "Higher layers are drawn on top."},
                                "cut": {
                                    "type": "array",
                                    "items": number_or_null,
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "description": "In and out points in the scene's playing time.",
                                },
                                "speed": {
                                    "type": "number",
                                    "exclusiveMinimum": 0,
                                    "description": "How fast the clip plays: 2 is twice as fast, 0.5 slow motion (default 1).",
                                },
                                "events": {
                                    "type": "object",
                                    "description": "The scene's events on this clip: fixed at a second of the clip, or coupled to a word of the scene's script.",
                                    "additionalProperties": {
                                        "oneOf": [
                                            {"type": "object", "required": ["time"], "additionalProperties": False, "properties": {"time": {"type": "number", "description": "Seconds from the clip's start."}}},
                                            {
                                                "type": "object",
                                                "required": ["word"],
                                                "additionalProperties": False,
                                                "properties": {"word": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer", "minimum": 0}], "minItems": 2, "maxItems": 2, "description": "Section id and word index in the scene's script."}},
                                            },
                                        ]
                                    },
                                },
                                "couple": {"type": "boolean", "description": "Couple every other event to the script word named like it (default true)."},
                            },
                        },
                    },
                    "events": {
                        "type": "object",
                        "description": "Times (seconds) of events for the whole timeline, such as clicks (a clip's own events are in the clip).",
                        "additionalProperties": {"type": "number"},
                    },
                    "tracks": {
                        "type": "object",
                        "description": "Names, visibility, mute, solo and volume of tracks, by number (only what differs from the default).",
                        "additionalProperties": False,
                        "properties": {
                            key: {
                                "type": "object",
                                "additionalProperties": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "name": {"type": "string"},
                                        "hidden": {"type": "boolean", "description": "Scene tracks: not drawn."},
                                        "locked": {"type": "boolean", "description": "Not edited in the preview."},
                                        "muted": {"type": "boolean"},
                                        "solo": {"type": "boolean", "description": "When tracks solo, only those are heard."},
                                        "volume": {"type": "number", "minimum": 0},
                                    },
                                },
                            }
                            for key in ("scenes", "audio")
                        },
                    },
                    "audio": {
                        "type": "array",
                        "description": "Sound files on the audio tracks (music, recorded talks); a scene's voice-over is its script's takes.",
                        "items": {
                            "type": "object",
                            "required": ["file"],
                            "additionalProperties": False,
                            "properties": {
                                "file": {"type": "string", "description": "Path inside the project, e.g. assets/audio/music.wav."},
                                "start": {"type": "number", "description": "Start in seconds."},
                                "track": {"type": "integer", "description": "Audio track (0 is the first)."},
                                "cut": {
                                    "type": "array",
                                    "items": number_or_null,
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "description": "In and out points in the file's seconds.",
                                },
                                "volume": {"type": "number", "minimum": 0, "description": "Loudness factor (default 1)."},
                                "fade_in": {"type": "number", "minimum": 0, "description": "Seconds over which it rises from silence at its start."},
                                "fade_out": {"type": "number", "minimum": 0, "description": "Seconds over which it falls to silence at its end."},
                            },
                        },
                    },
                },
            },
        },
    }


def _clip_entry(data: dict[str, Any]) -> ClipEntry:
    cut = data.get("cut")
    return ClipEntry(
        scene=data["scene"],
        start=data.get("start"),
        name=data.get("name"),
        layer=data.get("layer", 0),
        cut=None if cut is None else (cut[0], cut[1]),
        speed=_speed(data.get("speed", 1.0)),
        events=_clip_events(data.get("events", {})),
        couple=bool(data.get("couple", True)),
    )


def _clip_events(value: Any) -> dict[str, float | tuple[str, int]]:
    """``{"name": {"time": seconds} | {"word": [section, index]}}``."""
    if not isinstance(value, dict):
        raise ValueError(f"a clip's events are a mapping, not {value!r}")
    events: dict[str, float | tuple[str, int]] = {}
    for name, event in value.items():
        if isinstance(event, dict) and set(event) == {"time"}:
            events[name] = float(event["time"])
        elif isinstance(event, dict) and set(event) == {"word"} and len(event["word"]) == 2:
            events[name] = (str(event["word"][0]), int(event["word"][1]))
        else:
            raise ValueError(f'a clip event is {{"time": seconds}} or {{"word": [section, index]}}, not {event!r}')
    return events


def _speed(value: Any) -> float:
    speed = float(value)
    if not speed > 0.0:
        raise ValueError(f"a clip's speed must be positive, not {value!r}")
    return speed


TRACK_FIELDS = {"name": str, "hidden": bool, "locked": bool, "muted": bool, "solo": bool, "volume": float}


def _track(data: Any, where: str) -> Track:
    _check_keys(data, list(TRACK_FIELDS), where)
    track = Track(**{key: kind(data[key]) if kind is float else data[key] for key, kind in TRACK_FIELDS.items() if key in data})
    if not isinstance(track.name, str) or not all(isinstance(getattr(track, key), bool) for key in ("hidden", "locked", "muted", "solo")):
        raise ValueError(f"{where}: a track has a name (text), hidden, locked, muted and solo (true or false) and a volume")
    if track.volume < 0:
        raise ValueError(f"{where}: a track's volume is at least 0")
    return track


def _tracks_json(scenes: dict[int, Track], audio: dict[int, Track]) -> dict[str, Any]:
    """The tracks that differ from the default, with only what differs."""
    default = Track()
    result = {}
    for key, tracks in (("scenes", scenes), ("audio", audio)):
        changed = {str(index): {name: getattr(track, name) for name in TRACK_FIELDS if getattr(track, name) != getattr(default, name)} for index, track in sorted(tracks.items())}
        changed = {index: data for index, data in changed.items() if data}
        if changed:
            result[key] = changed
    return result


def _audio_entry(data: dict[str, Any]) -> AudioEntry:
    cut = data.get("cut")
    file = data.get("file")
    if not isinstance(file, str):
        raise ValueError("an audio clip needs a file (a path inside the project)")
    return AudioEntry(
        file=file,
        start=float(data.get("start", 0.0)),
        track=int(data.get("track", 0)),
        cut=None if cut is None else (cut[0], cut[1]),
        volume=float(data.get("volume", 1.0)),
        fade_in=max(0.0, float(data.get("fade_in", 0.0))),
        fade_out=max(0.0, float(data.get("fade_out", 0.0))),
    )


def _audio_json(entry: AudioEntry) -> dict[str, Any]:
    data: dict[str, Any] = {"file": entry.file}
    data["start"] = entry.start
    if entry.track:
        data["track"] = entry.track
    if entry.cut is not None:
        data["cut"] = list(entry.cut)
    if entry.volume != 1.0:
        data["volume"] = entry.volume
    if entry.fade_in:
        data["fade_in"] = entry.fade_in
    if entry.fade_out:
        data["fade_out"] = entry.fade_out
    return data


def _clip_json(entry: ClipEntry) -> dict[str, Any]:
    data: dict[str, Any] = {"scene": entry.scene}
    if entry.start is not None:
        data["start"] = entry.start
    if entry.name is not None:
        data["name"] = entry.name
    if entry.layer:
        data["layer"] = entry.layer
    if entry.cut is not None:
        data["cut"] = list(entry.cut)
    if entry.speed != 1.0:
        data["speed"] = entry.speed
    if entry.events:
        data["events"] = {name: {"time": value} if isinstance(value, float) else {"word": list(value)} for name, value in entry.events.items()}
    if not entry.couple:
        data["couple"] = False
    return data
