"""The edits the preview page makes, as commands that can be undone.

Every edit is a :class:`UICommand`: plain data saying what to change.
:meth:`ProjectEditor.run <manimx.apps.editor.editing.ProjectEditor.run>` applies
it and gets back the command that undoes it, which it keeps on the undo
stack; undoing runs that command and keeps *its* inverse on the redo
stack. So every command only has to know how to apply itself and what
its inverse is, and undo and redo are the same operation.

    command = parse("/api/clip", {"index": 0, "start": 2.0})  # EditClips
    editor.run(command)                                        # moved
    editor.undo()                                              # back again
    editor.redo()                                              # moved again

Design decisions:

* **Commands are data, the editor applies them.** A command does not
  touch the project itself; the editor dispatches on its type with
  ``match`` (see ``ProjectEditor._apply``). The rules of the project (a
  following clip keeps its place when the one before is removed, ...) stay
  in one place, and a command is easy to test and to print.
* **Inverses are computed when a command runs**, from the state it
  changes, not stored with it: a redo after an undo is exact even when
  other edits changed things around it.
* **A drag is one step.** The page sends a live edit at every step of a
  drag, all with the same ``gesture`` id. Only the first step's inverse is
  kept, so one undo puts the dragged clips back where the drag started
  (see ``ProjectEditor.run``).
* **Removed clips are kept, not prepared again.** Undoing a removal puts
  the very same clip (with its prepared scene, cut and speed) back; only a
  scene whose file changed in the meantime is prepared again.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...project import ClipEntry

if TYPE_CHECKING:
    from ...playback.timing import Clip
    from ...voice.script import Script

CLIP_FIELDS = ("start", "layer", "cut", "speed", "events", "couple")


class EditError(ValueError):
    """An edit that does not fit the project (the page shows the message)."""


class UICommand(ABC):
    """One edit of the project from the preview page (see the module docs)."""

    @property
    @abstractmethod
    def label(self) -> str:
        """What the edit does, for the page's undo and redo buttons."""


@dataclass(frozen=True)
class ClipEdit:
    """New values for some of a clip entry's fields (:data:`CLIP_FIELDS`)."""

    index: int
    updates: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class EditClips(UICommand):
    """Change clips' start, layer, cut or speed (a drag moves several at once)."""

    edits: tuple[ClipEdit, ...]

    @property
    def label(self) -> str:
        fields = {key for edit in self.edits for key, _ in edit.updates}
        verb = "cut" if "cut" in fields else "move" if fields & {"start", "layer"} else "change the speed of"
        return f"{verb} {_clips(len(self.edits))}"


@dataclass(frozen=True)
class AddClip(UICommand):
    """Put a new clip of ``scene`` on the timeline (it is prepared then),
    at position ``index`` of the clip list (None: last)."""

    scene: str
    start: float
    layer: int = 0
    cut: tuple[float | None, float | None] | None = None
    speed: float = 1.0
    index: int | None = None

    @property
    def label(self) -> str:
        return f"add {self.scene}"


@dataclass(frozen=True)
class RemoveClips(UICommand):
    """Take clips off the timeline. A clip that followed a removed one keeps
    its place, unless ``keep_followers`` is off (undoing an added clip: the
    next clip follows the one before again)."""

    indices: tuple[int, ...]
    keep_followers: bool = True

    @property
    def label(self) -> str:
        return f"remove {_clips(len(self.indices))}"


@dataclass(frozen=True)
class SplitClips(UICommand):
    """Split each clip at global ``time`` in two: the clip is cut to end
    there, and a new clip of its scene starts there, cut to go on from the
    same point, with its layer and speed."""

    indices: tuple[int, ...]
    time: float

    @property
    def label(self) -> str:
        return f"split {_clips(len(self.indices))}"


@dataclass(frozen=True)
class DuplicateClips(UICommand):
    """A copy of each clip (its cut, layer and speed), right after it."""

    indices: tuple[int, ...]

    @property
    def label(self) -> str:
        return f"duplicate {_clips(len(self.indices))}"


@dataclass(frozen=True)
class AddAudio(UICommand):
    """Put a sound file of the project on an audio track, at position
    ``index`` of the audio clip list (None: last)."""

    file: str
    start: float
    track: int = 0
    cut: tuple[float | None, float | None] | None = None
    volume: float = 1.0
    index: int | None = None
    fade_in: float = 0.0
    fade_out: float = 0.0

    @property
    def label(self) -> str:
        return f"add {self.file.rsplit('/', 1)[-1]}"


@dataclass(frozen=True)
class RemoveAudio(UICommand):
    """Take audio clips off their tracks."""

    indices: tuple[int, ...]

    @property
    def label(self) -> str:
        return f"remove {_count(len(self.indices), 'an audio clip', 'audio clips')}"


@dataclass(frozen=True)
class EditAudio(UICommand):
    """Change audio clips' start, track, cut or volume."""

    edits: tuple[ClipEdit, ...]

    @property
    def label(self) -> str:
        fields = {key for edit in self.edits for key, _ in edit.updates}
        verb = "cut" if "cut" in fields else "move" if fields & {"start", "track"} else "fade" if fields & {"fade_in", "fade_out"} else "change the volume of"
        return f"{verb} {_count(len(self.edits), 'an audio clip', 'audio clips')}"


@dataclass(frozen=True)
class Batch(UICommand):
    """Several commands as one step: run in order, undone in reverse."""

    commands: tuple[UICommand, ...]
    name: str

    @property
    def label(self) -> str:
        return self.name


@dataclass(frozen=True)
class RemovedClip:
    """A clip taken off the timeline, as it was, to put back."""

    index: int
    entry: ClipEntry
    clip: Clip
    follower: ClipEntry | None
    """The next clip's entry before the removal, when it followed this clip
    (it got this clip's start then, to keep its place)."""
    scene_version: int
    """The editor's version of the scene when it was removed: a newer one
    means the scene's file changed, and the clip is prepared again."""


@dataclass(frozen=True)
class InsertClips(UICommand):
    """Put removed clips back (the undo of :class:`RemoveClips`), in index order."""

    clips: tuple[RemovedClip, ...]

    @property
    def label(self) -> str:
        return f"restore {_clips(len(self.clips))}"


@dataclass(frozen=True)
class SetEvent(UICommand):
    """Set an event's time, or with None remove it."""

    name: str
    time: float | None

    @property
    def label(self) -> str:
        return f"time {self.name}" if self.time is not None else f"remove {self.name}"


@dataclass(frozen=True)
class SetScript(UICommand):
    """Make scene ``scene``'s script this one (None: delete it)."""

    scene: str
    script: Script | None

    @property
    def label(self) -> str:
        return f"{'change' if self.script is not None else 'delete'} the script of {self.scene}"


SCRIPT_CHANGES = {
    "edit": "edit the script",
    "move_section": "move a section",
    "resize_section": "resize a section",
    "move_words": "time words",
    "choose": "choose the words that count",
    "spread_words": "spread the words evenly",
    "fit_length": "fit a section to its words",
    "equal_gaps": "make the gaps equal",
    "move_take": "move a take",
    "remove_take": "remove a take",
}
"""The changes a script takes (methods of voice.script.Script), and their labels."""


@dataclass(frozen=True)
class ChangeScript(UICommand):
    """Change scene ``scene``'s script: ``change`` (a name of
    SCRIPT_CHANGES, a method of Script) with ``args``. ``edit`` makes a
    script if the scene has none."""

    scene: str
    change: str
    args: tuple[Any, ...]

    @property
    def label(self) -> str:
        return f"{SCRIPT_CHANGES[self.change]} of {self.scene}"


@dataclass(frozen=True)
class EditTrack(UICommand):
    """Change a track: ``kind`` "scenes" or "audio", its ``index``, and
    any of name, hidden, locked, muted, solo and volume."""

    kind: str
    index: int
    updates: tuple[tuple[str, Any], ...]

    @property
    def label(self) -> str:
        keys = {key for key, _ in self.updates}
        what = "rename" if keys == {"name"} else "change the volume of" if keys == {"volume"} else "change"
        return f"{what} a track"


@dataclass(frozen=True)
class SetSetting(UICommand):
    """Set the project setting at ``path``."""

    path: tuple[str, ...]
    value: Any

    @property
    def label(self) -> str:
        return f"set {'.'.join(self.path)}"


def parse(route: str, body: dict[str, Any]) -> UICommand:
    """The command a POST to ``route`` with JSON ``body`` asks for, checked."""
    match route, body:
        case "/api/clip", {"clips": list(edits)}:
            return EditClips(tuple(_clip_edit(edit) for edit in edits))
        case "/api/clip", {"index": _}:
            return EditClips((_clip_edit(body),))
        case "/api/clip/add", {"clips": list(clips)}:
            return Batch(tuple(_add_clip(clip) for clip in clips), f"paste {_clips(len(clips))}")
        case "/api/clip/add", {"scene": str()}:
            return _add_clip(body)
        case "/api/clip/remove", {"indices": list(indices)}:
            return RemoveClips(tuple(_index(index) for index in indices))
        case "/api/clip/split", {"indices": list(indices), "time": time}:
            return SplitClips(tuple(_index(index) for index in indices), _number(time, "time", minimum=0.0))
        case "/api/clip/duplicate", {"indices": list(indices)}:
            return DuplicateClips(tuple(_index(index) for index in indices))
        case "/api/event", {"name": str(name)} if name:
            time = body.get("time")
            return SetEvent(name, None if time is None else _number(time, "time", minimum=0.0))
        case "/api/setting", {"path": list(path)} if path and all(isinstance(part, str) for part in path):
            return SetSetting(tuple(path), body.get("value"))
        case "/api/audio/add", {"clips": list(clips)}:
            return Batch(tuple(_add_audio(clip) for clip in clips), f"paste {_count(len(clips), 'an audio clip', 'audio clips')}")
        case "/api/audio/add", {"file": str()}:
            return _add_audio(body)
        case "/api/audio/remove", {"indices": list(indices)}:
            return RemoveAudio(tuple(_index(index) for index in indices))
        case "/api/audio/edit", {"clips": list(edits)}:
            return EditAudio(tuple(_audio_edit(edit) for edit in edits))
        case "/api/audio/edit", {"index": _}:
            return EditAudio((_audio_edit(body),))
        case "/api/script", {"scene": str(scene), "text": str(text)} if scene:
            return ChangeScript(scene, "edit", (text,))
        case "/api/script", {"scene": str(scene), "delete": True} if scene:
            return SetScript(scene, None)
        case "/api/script/change", {"scene": str(scene), "change": str(change)} if scene and change in SCRIPT_CHANGES and change != "edit":
            return ChangeScript(scene, change, _script_args(change, body))
        case "/api/track", {"kind": "scenes" | "audio" as kind, "index": index}:
            return EditTrack(kind, _layer(index), tuple(track_updates({key: value for key, value in body.items() if key not in ("kind", "index")}).items()))
        case "/api/track", _:
            raise EditError(f"{route} does not take {body}")
        case "/api/script" | "/api/script/change", _:
            raise EditError(f"{route} does not take {body}")
        case "/api/audio/add" | "/api/audio/remove" | "/api/audio/edit", _:
            raise EditError(f"{route} does not take {body}")
        case "/api/clip" | "/api/clip/add" | "/api/clip/remove" | "/api/clip/split" | "/api/clip/duplicate" | "/api/event" | "/api/setting", _:
            raise EditError(f"{route} does not take {body}")
    raise EditError(f"no edit {route}")


def clip_updates(changes: dict[str, Any]) -> dict[str, Any]:
    """``changes`` to a clip entry, checked."""
    unknown = set(changes) - set(CLIP_FIELDS)
    if unknown:
        raise EditError(f"clips have no {', '.join(sorted(unknown))}")
    updates: dict[str, Any] = {}
    for key, value in changes.items():
        match key, value:
            case "start", None:
                updates[key] = None
            case "start", _:
                updates[key] = _number(value, "start", minimum=0.0)
            case "layer", _:
                updates[key] = _layer(value)
            case "cut", _:
                updates[key] = _cut(value)
            case "speed", _:
                updates[key] = _number(value, "speed")
                if updates[key] <= 0.0:
                    raise EditError("a speed must be positive")
            case "events", dict():
                updates[key] = {str(name): _clip_event(event) for name, event in value.items()}
            case "events", _:
                raise EditError('a clip\'s events are {"name": {"time": seconds} or {"word": [section, index]}}')
            case "couple", bool():
                updates[key] = value
            case "couple", _:
                raise EditError("couple is true or false")
    return updates


AUDIO_FIELDS = ("start", "track", "cut", "volume", "fade_in", "fade_out")


def audio_updates(changes: dict[str, Any]) -> dict[str, Any]:
    """``changes`` to an audio entry, checked."""
    unknown = set(changes) - set(AUDIO_FIELDS)
    if unknown:
        raise EditError(f"audio clips have no {', '.join(sorted(unknown))}")
    updates: dict[str, Any] = {}
    for key, value in changes.items():
        match key:
            case "start":
                updates[key] = _number(value, "start", minimum=0.0)
            case "track":
                updates[key] = _layer(value)
                if updates[key] < 0:
                    raise EditError("audio tracks start at 0")
            case "cut":
                updates[key] = _cut(value)
            case "volume":
                updates[key] = _number(value, "volume", minimum=0.0)
            case "fade_in" | "fade_out":
                updates[key] = _number(value, key.replace("_", " "), minimum=0.0)
    return updates


def _add_audio(body: Any) -> AddAudio:
    """``{"file", "start", "track", "cut", "volume", "fade_in", "fade_out"}``."""
    if not isinstance(body, dict) or not isinstance(body.get("file"), str):
        raise EditError("an audio clip needs a file")
    updates = audio_updates({key: body[key] for key in AUDIO_FIELDS if key in body})
    return AddAudio(
        body["file"], updates.get("start", 0.0), updates.get("track", 0), updates.get("cut"), updates.get("volume", 1.0),
        fade_in=updates.get("fade_in", 0.0), fade_out=updates.get("fade_out", 0.0),
    )  # fmt: skip


def _audio_edit(edit: Any) -> ClipEdit:
    if not isinstance(edit, dict):
        raise EditError("an audio clip edit is an object")
    changes = {key: value for key, value in edit.items() if key != "index"}
    return ClipEdit(_index(edit.get("index")), tuple(audio_updates(changes).items()))


def track_updates(changes: dict[str, Any]) -> dict[str, Any]:
    """``changes`` to a track, checked."""
    updates: dict[str, Any] = {}
    for key, value in changes.items():
        match key, value:
            case "name", str():
                updates[key] = value.strip()[:60]
            case "hidden" | "locked" | "muted" | "solo", bool():
                updates[key] = value
            case "volume", _:
                updates[key] = min(_number(value, "volume", minimum=0.0), 4.0)
            case _:
                raise EditError(f"tracks have no {key} like {value!r}")
    return updates


def _clip_event(event: Any) -> float | tuple[str, int]:
    """``{"time": seconds}`` or ``{"word": [section, index]}``, checked."""
    match event:
        case {"time": time} if len(event) == 1:
            return _number(time, "an event's time", minimum=0.0)
        case {"word": [str(section), index]} if len(event) == 1:
            return (section, _index(index))
    raise EditError('a clip event is {"time": seconds} or {"word": [section, index]}')


def _script_args(change: str, body: dict[str, Any]) -> tuple[Any, ...]:
    """The arguments of script change ``change`` from ``body``, checked."""

    def text(key: str) -> str:
        value = body.get(key)
        if not isinstance(value, str) or not value:
            raise EditError(f"{change} needs {key}")
        return value

    match change:
        case "move_section":
            return (text("section"), _number(body.get("start"), "start", minimum=0.0))
        case "resize_section":
            return (text("section"), _number(body.get("length"), "length", minimum=0.0))
        case "move_words":
            words = body.get("words")
            if not isinstance(words, list) or not words:
                raise EditError("move_words needs words")
            track = text("track")
            if track not in ("script", "audio"):
                raise EditError('a word track is "script" or "audio"')
            return (text("section"), track, [_word_time(word) for word in words])
        case "choose":
            track = text("track")
            if track not in ("script", "audio"):
                raise EditError('a word track is "script" or "audio"')
            return (text("section"), track)
        case "spread_words" | "fit_length":
            return (text("section"),)
        case "equal_gaps":
            sections = body.get("sections")
            if not isinstance(sections, list) or len(sections) < 2 or not all(isinstance(id, str) for id in sections):
                raise EditError("equal_gaps needs two sections or more")
            return (list(sections), _number(body.get("gap", 0.4), "gap", minimum=0.0))
        case "move_take":
            return (text("take"), _number(body.get("start"), "start"))
        case "remove_take":
            return (text("take"),)
    raise EditError(f"no script change {change}")


def _word_time(word: Any) -> tuple[int, float, float]:
    """``{"index", "start", "length"}`` of a word, checked."""
    if not isinstance(word, dict):
        raise EditError("a word's time is an object")
    start = _number(word.get("start"), "start", minimum=0.0)
    length = _number(word.get("length"), "length", minimum=0.0)
    return (_index(word.get("index")), start, length)


def _add_clip(body: Any) -> AddClip:
    """``{"scene", "start", "layer", "cut", "speed"}`` (all but the scene optional)."""
    if not isinstance(body, dict) or not isinstance(body.get("scene"), str):
        raise EditError("a new clip needs a scene")
    updates = clip_updates({key: body[key] for key in ("layer", "cut", "speed") if key in body})
    start = _number(body.get("start", 0.0), "start", minimum=0.0)
    return AddClip(body["scene"], start, updates.get("layer", 0), updates.get("cut"), updates.get("speed", 1.0))


def _clip_edit(edit: Any) -> ClipEdit:
    if not isinstance(edit, dict):
        raise EditError("a clip edit is an object")
    changes = {key: value for key, value in edit.items() if key != "index"}
    return ClipEdit(_index(edit.get("index")), tuple(clip_updates(changes).items()))


def _index(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EditError(f"there is no clip {value!r}")
    return value


def _layer(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EditError("a layer is a whole number")
    return value


def _number(value: Any, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditError(f"{name} must be a number")
    if minimum is not None and value < minimum:
        raise EditError(f"{name} must be at least {minimum:g}")
    return float(value)


def _cut(value: Any) -> tuple[float | None, float | None] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise EditError("a cut is [in, out]")
    cut_in, cut_out = (None if point is None else _number(point, "a cut point", minimum=0.0) for point in value)
    if cut_in is not None and cut_out is not None and cut_out <= cut_in:
        raise EditError("a cut's out point must come after its in point")
    return None if cut_in is None and cut_out is None else (cut_in, cut_out)


def _clips(count: int) -> str:
    return _count(count, "a clip", "clips")


def _count(count: int, one: str, many: str) -> str:
    return one if count == 1 else f"{count} {many}"


__all__ = [
    "AUDIO_FIELDS",
    "CLIP_FIELDS",
    "AddAudio",
    "AddClip",
    "Batch",
    "ChangeScript",
    "ClipEdit",
    "DuplicateClips",
    "EditAudio",
    "EditClips",
    "EditError",
    "InsertClips",
    "RemoveAudio",
    "RemoveClips",
    "RemovedClip",
    "SCRIPT_CHANGES",
    "SetEvent",
    "SetScript",
    "SetSetting",
    "SplitClips",
    "UICommand",
    "clip_updates",
    "parse",
]
