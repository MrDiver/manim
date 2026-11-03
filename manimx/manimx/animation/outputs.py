"""Outputs: each window or file is its own picture (design.md 3.9).

A :class:`~manimx.renderer.config.Frame` is the views of one picture,
composited by one pipeline at one size. A presenter needs several
pictures at once (the audience view, the current and next slide in the
presenter window, a camera preview), each at its own size and maybe
through its own camera, so each is an :class:`Output` with its own
render pipeline:

    views = outputs_at([Output("audience", clip, None, 1920, 1080),
                        Output("next", clip, "close", 480, 270, time_offset=1.0)], t)

Decisions:

* **One view per Output**, not one Frame: an Output names one clip and
  one camera, so it never composites layers; a timeline's layered
  picture stays ``Timeline.frame_at``.
* **time_offset**, not a second clip: the presenter's "next" picture is a
  later time of the same clip.
* **Evaluation per Output.** The cameras prototype measured caching one
  evaluation per (scene, compiled time) as slower than evaluating again,
  so each Output asks its scene's plan on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..renderer.config import ViewState
from .timing import Clip


@dataclass
class Output:
    """One picture made per frame: ``clip`` through the camera named
    ``camera`` (None: the one its scene's ``cut_to`` cuts name) at
    ``pixel_width`` x ``pixel_height``, ``time_offset`` seconds later than
    the frame."""

    name: str
    clip: Clip | None
    camera: str | None = None
    pixel_width: int = 1280
    pixel_height: int = 720
    time_offset: float = 0.0


def outputs_at(outputs: list[Output], t: float) -> dict[str, ViewState]:
    """The view of each Output whose clip shows something at global time
    ``t`` (plus its ``time_offset``), by Output name."""
    views = {}
    for output in outputs:
        clip = output.clip
        if clip is None:
            continue
        at = t + output.time_offset
        compiled = clip.compiled_time(at)
        if compiled is not None:
            views[output.name] = clip.scene.plan.frame_at(compiled, global_time=at, uid=clip.uid, camera=output.camera or clip.camera)
    return views


__all__ = ["Output", "outputs_at"]
