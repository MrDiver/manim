"""A Performance as a Timeline: one Clip per visit (design §3.5, §3.8, §6).

:func:`visit_scene` turns one :class:`Visit` of a slide into a
:class:`PreparedScene` that a single :class:`Clip` shows exactly as the
audience saw it, and the visit's audio marks.

Decisions:

* **The recorded Log is reused, never replayed.** The visit's scene is a
  new :class:`PreparedScene` record over the slide runner's tracks,
  placements and plan (the same objects); only its segments are new. A
  fragment only ever changes the Log from its own time on, so the Log as
  it was when the Performance stopped is right for every earlier visit.
* **A visit clip contains only played pieces.** The slide's local stretch
  ``[local_start, local_end]`` is cut into the played parts of its
  segments. A zero-length segment inside it (a jump, such as a game's
  end) is a piece of its own, so the picture jumps where it did live.
* **A hold is audio time, not picture time** (the presenter talking).
  A piece that resumes after a hold waits for an **audio mark**
  ``<clip>:mark:<n>``: an event at the second of the recording where the
  click came. The visit's entry is the mark ``<clip>:mark:in`` (the
  clip's ``start_event``) and its exit a zero-length last piece waiting
  for ``<clip>:mark:out``. So ``set_speed`` and ``set_scale`` scale only
  played pieces and the holds absorb the difference; a piece slowed past
  its click starts late, never early (``Timeline._place`` takes the later
  of the mark and the previous piece's end). Moving or cutting the audio
  moves the marks, and the picture follows.
* **Pieces without a hold between them are chained**: piece ``n`` waits
  for ``<clip>:piece:<n>``, which piece ``n - 1`` emits at its end.
* **Emits are scoped to the clip** (``<clip>:<event>``), as in
  ``offline_timeline``: two visits of one slide never fire one event
  twice. Retimes keep their names: they bind to events such as spoken words.
* **A sound that started before the visit and still plays is carried**
  into its first piece at a negative time, so it plays on from where the
  visit enters it (``Clip.placed_sounds`` skips into it). **Every sound
  stops when the visit ends** (it is cut there): leaving the slide
  silenced it. A later visit runs the slide from its beginning, so its
  sounds start again there; carrying only matters for a format 1
  recording, whose visits are stretches of one run.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ..animation.audio import Sound, SoundEvent
from ..animation.scene import Retime, Emit, Segment

if TYPE_CHECKING:
    from .presentation import Visit
    from .runner import SceneRunner
    from ..animation.scene import PreparedScene

EPS = 1e-9


def mark_name(clip: str, n: int | str) -> str:
    """The audio mark ``n`` of the visit clip named ``clip`` (``in``, ``out`` or a piece number)."""
    return f"{clip}:mark:{n}"


def visit_scene(runner: SceneRunner, visit: Visit, local_end: float, name: str) -> tuple[PreparedScene, dict[str, float]]:
    """The scene of a clip showing ``visit`` and its audio marks, as event
    name -> time on the presentation clock (see the module docs);
    ``local_end`` is where the slide's clock was when the visit ended."""
    log = runner.prepared
    segments = log.segments
    starts = runner.segment_starts  # local start of each segment whose event came
    l0, l1 = visit.local_start, local_end
    pieces: list[Segment] = []
    marks = {mark_name(name, "in"): visit.start}

    def on_audio(local: float) -> float:
        return visit.start + local - l0  # the slide's clock ran with the audio

    def add(offset: float, duration: float, mark: float | str | None = None, emits=(), retimes=(), sounds=()) -> None:
        n = len(pieces)
        waits = None
        if mark is not None:
            waits = mark_name(name, "out" if mark == "out" else n)
            marks[waits] = on_audio(l1) if mark == "out" else mark
        elif pieces:
            waits = f"{name}:piece:{n}"
            last = pieces[-1]
            pieces[-1] = dataclasses.replace(last, emits=(*last.emits, Emit(waits, last.duration)))
        play = sum(piece.duration for piece in pieces)
        pieces.append(Segment(n, offset, duration, waits, tuple(emits), play, tuple(retimes), tuple(sounds)))

    held_at: float | None = None  # compiled time the clip holds at (None: running)
    for i, start in enumerate(starts):
        segment = segments[i]
        end = start + segment.duration
        a, b = max(start, l0), min(end, l1)
        jump = segment.duration <= EPS and l0 - EPS <= start <= l1 + EPS
        if b - a > EPS or jump:
            if not pieces and a > l0 + EPS:  # entered during a hold: show the held point first
                add(segment.offset if held_at is None else held_at, 0.0)
            mark = on_audio(a) if pieces and held_at is not None else None
            ca, cb = segment.offset + a - start, segment.offset + b - start
            if jump:
                ca = cb = segment.offset

            def inside(time: float, ca: float = ca, cb: float = cb, segment: Segment = segment) -> bool:
                return ca - EPS <= segment.offset + time <= cb + EPS

            def moved(time: float, ca: float = ca, segment: Segment = segment) -> float:
                return segment.offset + time - ca  # segment time -> piece time

            add(
                ca, cb - ca, mark,
                [Emit(f"{name}:{emit.event}", moved(emit.time)) for emit in segment.emits if inside(emit.time)],
                [Retime(retime.name, moved(retime.time)) for retime in segment.retimes if inside(retime.time)],
                [
                    SoundEvent(until(sound.sound, l1 - (start + sound.time)), moved(sound.time), sound.volume)
                    for sound in segment.sounds
                    if inside(sound.time) and start + sound.time >= l0 - EPS
                ],
            )  # fmt: skip
            held_at = None
        held_until = starts[i + 1] if i + 1 < len(starts) else float("inf")
        if min(held_until, l1) - max(end, l0) > EPS:
            held_at = segment.end
    if not pieces:
        add(log.duration if held_at is None else held_at, 0.0)
    last = pieces[-1]
    add(last.offset + last.duration, 0.0, "out")  # shown until the exit mark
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
    return scene, marks


def until(sound: Sound, seconds: float) -> Sound:
    """``sound`` cut to its first ``seconds`` (itself when not longer)."""
    count = round(seconds * sound.sample_rate)
    return sound if count >= len(sound.samples) else Sound(sound.samples[:count], sound.sample_rate)


__all__ = ["mark_name", "visit_scene"]
