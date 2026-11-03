"""A Performance as a Timeline: one Clip per visit (design §3.5, §6).

:func:`visit_scene` turns one :class:`Visit` of a slide into a
:class:`PreparedScene` that a single :class:`Clip` placed at the visit's
start shows exactly as the audience saw it.

Decisions:

* **The recorded Log is reused, never replayed.** The visit's scene is a
  new :class:`PreparedScene` record over the slide runner's tracks,
  placements and plan (the same objects); only its segments are new. A
  fragment only ever changes the Log from its own time on, so the Log as
  it was when the Performance stopped is right for every earlier visit.
* **A visit is one clip; its pieces are chained through emits.** The
  slide's local stretch ``[local_start, local_end]`` is cut into pieces:
  the played parts of its segments, and holds (a segment waiting for its
  click). Piece ``n`` waits for ``<clip>:piece:<n>``, which piece ``n - 1``
  emits at its end, so ``Clip.move`` moves the whole visit.
* **A hold is a piece ``HOLD`` long in compiled time, at the held time,
  scaled** to the hold's real length (``Clip.scales``), since a segment
  cannot have zero length. ``HOLD`` is far below ``SEGMENT_GAP``, so the
  hold never shows the next segment.
* **Emits are scoped to the clip** (``<clip>:<event>``), as in
  ``offline_timeline``: two visits of one slide never fire one event
  twice. Cues keep their names: they bind to events such as spoken words.
* **A sound that started before the visit and still plays is carried**
  into its first piece at a negative time, so it plays on from where the
  visit enters it (``Clip.placed_sounds`` skips into it). **Every sound
  stops when the visit ends** (it is cut there): leaving the slide
  silenced it, and a later visit carries it on again.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from .audio import Sound, SoundEvent
from .scene import Cue, Emit, Segment

if TYPE_CHECKING:
    from .presentation import Visit
    from .runner import SceneRunner
    from .scene import PreparedScene

HOLD = 1e-3
"""Compiled length of a hold piece."""

EPS = 1e-9


def visit_scene(runner: SceneRunner, visit: Visit, local_end: float, name: str) -> tuple[PreparedScene, dict[int, float]]:
    """The scene and the per-piece scales of a clip showing ``visit``
    (see the module docs); ``local_end`` is where the slide's clock was
    when the visit ended."""
    log = runner.prepared
    segments = log.segments
    starts = runner._starts()  # local start of each segment whose event came
    l0, l1 = visit.local_start, local_end
    pieces: list[Segment] = []
    scales: dict[int, float] = {}

    def add(offset: float, duration: float, emits=(), cues=(), sounds=()) -> int:
        n = len(pieces)
        if pieces:
            last = pieces[-1]
            pieces[-1] = dataclasses.replace(last, emits=(*last.emits, Emit(f"{name}:piece:{n}", last.duration)))
        play = sum(piece.duration for piece in pieces)
        waits = f"{name}:piece:{n}" if n else None
        pieces.append(Segment(n, offset, duration, waits, tuple(emits), play, tuple(cues), tuple(sounds)))
        return n

    def hold(at: float, length: float) -> None:
        duration = (at + HOLD) - at  # exact in floats: the scale gives the length to the last bit
        scales[add(at, duration)] = length / duration

    for i, start in enumerate(starts):
        segment = segments[i]
        end = start + segment.duration
        a, b = max(start, l0), min(end, l1)
        if b - a > EPS:
            ca, cb = segment.offset + a - start, segment.offset + b - start

            def inside(time: float, ca: float = ca, cb: float = cb, segment: Segment = segment) -> bool:
                return ca - EPS <= segment.offset + time <= cb + EPS

            def moved(time: float, ca: float = ca, segment: Segment = segment) -> float:
                return segment.offset + time - ca  # segment time -> piece time

            add(
                ca, cb - ca,
                [Emit(f"{name}:{emit.event}", moved(emit.time)) for emit in segment.emits if inside(emit.time)],
                [Cue(cue.name, moved(cue.time)) for cue in segment.cues if inside(cue.time)],
                [
                    SoundEvent(until(sound.sound, l1 - (start + sound.time)), moved(sound.time), sound.volume)
                    for sound in segment.sounds
                    if inside(sound.time) and start + sound.time >= l0 - EPS
                ],
            )  # fmt: skip
        held_until = starts[i + 1] if i + 1 < len(starts) else float("inf")
        a, b = max(end, l0), min(held_until, l1)
        if b - a > EPS:
            hold(segment.end, b - a)
    if not pieces:
        hold(log.duration, max(l1 - l0, HOLD))
    carried = [
        SoundEvent(until(sound.sound, l1 - (start + sound.time)), -(l0 - (start + sound.time)), sound.volume)
        for start, segment in zip(starts, segments, strict=False)
        for sound in segment.sounds
        if start + sound.time < l0 - EPS < start + sound.time + sound.sound.duration
    ]
    if carried:
        pieces[0] = dataclasses.replace(pieces[0], sounds=(*carried, *pieces[0].sounds))
    scene = dataclasses.replace(log, duration=pieces[-1].end, segments=pieces)
    scene._plan = log.plan
    return scene, scales


def until(sound: Sound, seconds: float) -> Sound:
    """``sound`` cut to its first ``seconds`` (itself when not longer)."""
    count = round(seconds * sound.sample_rate)
    return sound if count >= len(sound.samples) else Sound(sound.samples[:count], sound.sample_rate)


__all__ = ["visit_scene"]
