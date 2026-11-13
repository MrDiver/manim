"""The player file: a recorded talk as a file that plays without Python.

    export_player_file(performance, "talk.mxplayer")      # an Exporter
    export_bundle(performance, "talk-site/")               # plus the player: a static web page
    header, look, audio, updates = read_player_file("talk.mxplayer")

ADR-0003 ("production is a file"): authoring applications write files,
viewers play them with parts that already exist. The player file holds
everything the Player view needs to show the talk: the scene changes of
every frame (the wire format the browser renderer reads), the talk's
structure (slides, visits, notes), the renderer's look and the audio.
Viewers play it in views/browser.html, where a port that reads the file
(views/fileport.js) stands where the Python Service stands in the Local
app; the Player view and the browser renderer are the same.

File layout: the bytes ``MXPLAYER``, then length-prefixed messages
(u32 little-endian length, then the bytes)::

    header    JSON (UTF-8): format, fps, duration, size, frames, keyframes,
              names, notes, visits
    look      JSON (UTF-8): background, samples, effects (as /look serves it)
    audio     a WAV file (empty: no audio)
    then one SceneUpdate per frame (port/messages.py), Output "player"

Decisions:

* **Keyframes for seeking.** An Update stream sends only changes, so
  reaching frame n means applying every update since the stream began.
  A new stream (a SceneUpdate with ``start``, the whole scene) begins at
  every visit and every :data:`KEYFRAME_SECONDS`, like a video's I-frames:
  a seek applies at most that many seconds of updates. ``keyframes``
  lists their frame numbers.
* **Frames at the file's fps, not the port's ticks.** 30 frames a second
  by default: half the size of 60, and a talk's motion rarely needs more.
* **Not interactive.** The file carries pictures, not the deck's code;
  pausing pauses. Trying a slide out (an Excursion) needs Python in the
  page (Pyodide, ADR-0003 step 4).
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import struct
from importlib import resources
from pathlib import Path
from typing import Any

from ..animation.performance import Performance
from ..animation.player import Player
from ..animation.presentation import Presentation, speaker_notes
from ..port.messages import SceneUpdate
from ..port.port import SceneStream, StreamKey
from ..renderer.config import RenderConfig
from ..renderer.effects import encode_effects

MAGIC = b"MXPLAYER"
FORMAT = 1
KEYFRAME_SECONDS = 2.0
"""A new stream (the whole scene) at least this often, for seeking."""
OUTPUT = "player"


def export_player_file(
    performance: Performance,
    path: str | Path,
    presentation: type[Presentation] | None = None,
    config: RenderConfig | None = None,
    effects: tuple = (),
    fps: float = 30.0,
) -> dict[str, Any]:
    """Write ``performance`` as a player file at ``path``; returns its header."""
    from .player import performance_wav

    config = config or RenderConfig(pixel_width=1280, pixel_height=720)
    player = Player(performance, presentation)
    slides = player.presentation().slides()
    names = [type(slide).__name__ for slide in slides]
    frames = max(1, math.floor(player.duration * fps) + 1)
    stream = SceneStream()
    updates: list[bytes] = []
    keyframes: list[int] = []
    for n in range(frames):
        t = min(n / fps, player.duration)
        key = StreamKey(player.visit_number_at(t), int(t // KEYFRAME_SECONDS))
        update = stream.update(OUTPUT, key, player.timeline.frame_at(t), config)
        if update.start:
            keyframes.append(n)
        updates.append(update.to_bytes())
    header = {
        "format": FORMAT,
        "fps": fps,
        "duration": player.duration,
        "size": [config.pixel_width, config.pixel_height],
        "frames": frames,
        "keyframes": keyframes,
        "names": names,
        "notes": [speaker_notes(slide) for slide in slides],
        "visits": [{"start": v.start, "slide": v.slide + 1, "name": names[v.slide]} for v in performance.visits],
    }
    look = {"background": list(config.background_rgba), "samples": config.msaa_samples, "effects": base64.b64encode(encode_effects(tuple(effects))).decode()}
    messages = [json.dumps(header).encode(), json.dumps(look).encode(), performance_wav(performance) or b"", *updates]
    with open(path, "wb") as file:
        file.write(MAGIC)
        for message in messages:
            file.write(struct.pack("<I", len(message)))
            file.write(message)
    return header


def read_player_file(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], bytes, list[SceneUpdate]]:
    """The header, look, audio (WAV bytes, empty without) and updates of a player file."""
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC):
        raise ValueError(f"{path} is not a manimx player file")
    messages, at = [], len(MAGIC)
    while at < len(data):
        (length,) = struct.unpack_from("<I", data, at)
        messages.append(data[at + 4 : at + 4 + length])
        at += 4 + length
    header, look = json.loads(messages[0]), json.loads(messages[1])
    if header.get("format") != FORMAT:
        raise ValueError(f"unknown player file format {header.get('format')}")
    return header, look, messages[2], [SceneUpdate.from_bytes(message) for message in messages[3:]]


BUNDLE = ("browser.html", "player.html", "drawing.js", "fileport.js")
"""The views a bundle needs besides the WebAssembly package (views/pkg)."""


def export_bundle(performance: Performance, folder: str | Path, presentation: type[Presentation] | None = None, **settings: Any) -> Path:
    """A folder to put on any web server: the player file (``talk.mxplayer``)
    and the player (``index.html``: views/browser.html, the Player view,
    drawing.js, fileport.js and the browser renderer). Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    export_player_file(performance, folder / "talk.mxplayer", presentation, **settings)
    views = resources.files("manimx").joinpath("views")
    for name in BUNDLE:
        (folder / ("index.html" if name == "browser.html" else name)).write_bytes(views.joinpath(name).read_bytes())
    package = Path(str(views.joinpath("pkg")))
    if not (package / "_core_bg.wasm").exists():
        raise FileNotFoundError("the browser renderer is not built: wasm-pack build (core/README.md) into manimx/views/pkg")
    shutil.copytree(package, folder / "pkg", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".gitignore", "README.md", "package.json"))
    return folder


__all__ = ["FORMAT", "KEYFRAME_SECONDS", "export_bundle", "export_player_file", "read_player_file"]
