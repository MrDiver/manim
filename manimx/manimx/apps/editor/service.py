"""The editor's Service: the project's timeline behind the port (ADR-0003, step 2).

    server = PreviewServer(timeline, settings)      # makes server.port
    # a view: ws://.../port (?draws=1 for a view that draws)

The preview page shows the frame at the playhead. Through the port it
gets that frame as scene changes (a browser with WebGPU draws it itself)
or as a JPEG, and a :class:`~manimx.port.messages.Changed` whenever the
timeline changes (an edit, a saved scene, a failed rebuild), which
replaces the page's long-polled ``/api/changes``.

Up: :class:`~manimx.port.messages.Seek` (the playhead, scrubbing or
playing). Edits, uploads, waveforms and rendering are requests the
editor's API answers (api.py; over HTTP or in the page): they are
request and answer, not a stream.

Decisions:

* **The playhead is the view's.** The page plays with its own clock
  (its sound's), and sends the time it shows; the Service never ticks.
  Seeking to a time costs one evaluation and one Update to a drawing
  view (about 0.05 ms), so playback needs no frame cache.
* **The picture's revision is (picture, time)**: the server's
  ``picture`` counter changes only with edits that change frames, so
  moving a sound sends a Changed but no new picture.
* **A new picture version starts a new Update stream**, as a new slide
  visit does when presenting: after an edit the scene may differ
  anywhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...playback.outputs import Output
from ...port.messages import Seek
from ...port.port import Shown, StreamKey, Widgets
from ...renderer.config import RenderConfig

if TYPE_CHECKING:
    from .server import PreviewServer


class EditorService:
    """The timeline of ``preview`` at the view's playhead."""

    def __init__(self, preview: PreviewServer) -> None:
        self.preview = preview
        self.time = 0.0

    @property
    def config(self) -> RenderConfig:
        return self.preview.settings.config

    @property
    def effects(self) -> tuple:
        return self.preview.effects

    def receive(self, message: Any) -> None:
        if not isinstance(message, Seek):
            raise ValueError(f"not a message for the editor: {message!r}")
        self.time = max(0.0, float(message.time))

    def tick(self) -> None:
        """Nothing moves on its own: the time is the view's."""

    def shown(self) -> list[Shown]:
        preview = self.preview
        with preview.lock:
            config = preview.settings.config
            output = Output("preview", None, pixel_width=config.pixel_width, pixel_height=config.pixel_height)
            frame = preview.frame_views(self.time)
            # An edit keeps the stream (preview.stream): a view that draws gets only what changed.
            return [Shown(output, StreamKey(preview.stream, None), (preview.picture, self.time), frame, self.time)]

    def state(self) -> dict[str, Any]:
        preview = self.preview
        return {"version": preview.version, "picture": preview.picture, "error": preview.error, "session": preview.session}

    def events(self) -> list[dict[str, Any]]:
        return []

    def widgets(self, output: str) -> Widgets | None:
        return None


__all__ = ["EditorService"]
