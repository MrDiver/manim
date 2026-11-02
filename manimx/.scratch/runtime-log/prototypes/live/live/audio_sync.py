"""Visit clips whose holds are bound to the performance audio.

Why the old visit clips break under ``Clip.set_speed``: a hold was a
HOLD_EPS piece stretched by its per-segment scale (``Clip.scales``), and
``set_speed`` overwrites every scale with ``1 / speed``, so each hold
shrinks back to ~1e-9 s and the rest of the visit runs early against the
audio.

The model here: a hold is not picture time, it is the presenter talking.
So a hold has no segment at all. A visit clip only has *content pieces*
(where the slide's live clip ran). A piece that resumes after a hold (a
click) waits for an *audio mark*: an event at a second of the performance
audio, exactly like a script word event. The clip holds at the previous
piece's end until then (``Clip.compiled_time`` already holds between
segments). The visit's entry is a mark too (``AnchoredClip.start_event``),
and its exit is a zero-length last piece waiting for the exit mark.

Consequences:
* ``set_speed`` / ``set_scale`` scale only played pieces; the holds absorb
  the difference and every click stays on its word (if a slowed piece runs
  past its click, the next piece starts late: ``max(mark, previous end)``).
* Trimming the audio (cutting a pause, moving the audio clip) moves the
  marks, so the picture follows the audio.
* ``Clip.move`` on an anchored clip shifts it by an offset from its entry
  mark (a deliberate nudge against the audio).
* A mark inside cut-away audio snaps to where the cut joins (the click
  happened during the removed talk, so it happens at the join).

New names: AudioMarks, AnchoredClip, AudioSyncedTimeline, synced_timeline,
visit_pieces, mark_name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from manimx.animation.scene import Cue, Emit, PreparedScene, Segment
from manimx.animation.timing import NEVER, AudioClip, Clip, Timeline


@dataclass(eq=False)
class AudioMarks(AudioClip):
    """An audio clip that also carries events at seconds of its sound
    (clicks, slide changes of a Performance)."""

    marks: dict[str, float] = field(default_factory=dict)
    """Event name -> second of the sound."""

    def events(self) -> dict[str, float]:
        events = dict(AudioClip.events(self))
        for event, seconds in self.marks.items():
            time = self.global_time(seconds)
            if time is not None:
                events[event] = time
        return events

    def split(self, at: float) -> AudioMarks:
        """Kdenlive razor at global time ``at``: this clip keeps the left
        part, the returned clip (added by the caller) is the right part."""
        seconds = (self.cut_in or 0.0) + at - self.start
        right = AudioMarks(self.sound, at, self.track, seconds, self.cut_out, self.volume, self.name, marks=dict(self.marks))
        self.cut_out = seconds
        return right


@dataclass(eq=False)
class AnchoredClip(Clip):
    """A clip whose start is an event's time plus ``nudge``."""

    start_event: str | None = None
    nudge: float = 0.0

    def move(self, start: float) -> Clip:
        anchor = self.start - self.nudge
        self.nudge = float(start) - anchor
        self.start = float(start)
        return self._changed()


class AudioSyncedTimeline(Timeline):
    """A Timeline that places AnchoredClips at their event (core: Clip.start_event)."""

    def word_events(self) -> dict[str, float]:
        events = super().word_events()
        # marks cut away snap to the end of the kept audio before them
        for audio in self.audio_clips:
            for event, seconds in getattr(audio, "marks", {}).items():
                if event in events:
                    continue
                before = [a.end for a in self.audio_clips if isinstance(a, AudioMarks) and event in a.marks
                          and (a.cut_out if a.cut_out is not None else a.source_length) <= seconds]
                if before:
                    events[event] = max(before)
        return events

    def _place(self, clip: Clip, known: dict[str, float], strict: bool) -> bool:
        if isinstance(clip, AnchoredClip) and clip.start_event in known:
            clip.start = known[clip.start_event] + clip.nudge
        return super()._place(clip, known, strict)


def mark_name(prefix: str, n: int | str) -> str:
    return f"{prefix}:mark{n}"


def visit_pieces(log: PreparedScene, live: Clip, visit, prefix: str) -> tuple[PreparedScene, dict[str, float]]:
    """Content pieces of one visit, and its marks in performance seconds."""
    live.timeline._ensure_resolved()
    l0, l1 = visit.local_start, visit.local_end
    timings = [t for t in live.timings if t is not None]
    pieces: list[Segment] = []
    marks: dict[str, float] = {mark_name(prefix, "in"): visit.start}
    to_audio = lambda local: visit.start + local - l0  # noqa: E731  (the slide's clock ran with the audio)

    def add(offset, duration, waits, emits=(), cues=(), sounds=()):
        n = len(pieces)
        if pieces and waits is None:  # chained: the piece before emits this one's start at its end
            waits = f"{prefix}:{n}"
            last = pieces[-1]
            pieces[-1] = Segment(last.index, last.offset, last.duration, last.waits_for,
                                 last.emits + (Emit(waits, last.duration),), last.play_offset, last.cues, last.sounds)
        play = sum(p.duration for p in pieces)
        pieces.append(Segment(n, offset, duration, waits if pieces else None, tuple(emits), play, tuple(cues), tuple(sounds)))

    held_at = None  # compiled point the clip is holding at (None: running)
    for i, timing in enumerate(timings):
        segment = log.segments[timing.index]
        a, b = max(timing.start, l0), min(timing.end, l1)
        jump = timing.end - timing.start <= 1e-9 and l0 <= timing.start <= l1  # zero-length segment: a cut in the picture
        if b - a > 1e-9 or jump:
            waits = None
            if pieces and held_at is not None:  # resumes after a hold: on the audio
                waits = mark_name(prefix, len(pieces))
                marks[waits] = to_audio(a)
            if not pieces and a > l0 + 1e-9:  # visit entered during a hold
                add(timing.compiled_at(a), 0.0, None)
                waits = mark_name(prefix, 1)
                marks[waits] = to_audio(a)
            ca, cb = timing.compiled_at(a), timing.compiled_at(b)
            rel = lambda x, seg=segment, ca=ca: seg.offset + x - ca  # noqa: E731
            inside = lambda x, seg=segment, ca=ca, cb=cb: ca - 1e-12 <= seg.offset + x <= cb + 1e-12  # noqa: E731
            emits = [Emit(m.event, rel(m.time)) for m in segment.emits if inside(m.time)]
            cues = [Cue(c.name, rel(c.time)) for c in segment.cues if inside(c.time)]
            sounds = [type(s)(s.sound, rel(s.time), s.volume) for s in segment.sounds
                      if ca <= segment.offset + s.time <= cb
                      or (not pieces and segment.offset + s.time < ca < segment.offset + s.time + s.sound.duration)]
            add(ca, cb - ca, waits, emits, cues, sounds)
            held_at = None
        hold_end = timings[i + 1].start if i + 1 < len(timings) else NEVER
        if min(hold_end, l1) - max(timing.end, l0) > 1e-9:
            held_at = timing.compiled_end
    if not pieces:
        add(held_at if held_at is not None else log.duration, 0.0, None)
    # the exit: a zero-length piece on the exit mark keeps the clip shown until then
    exit_mark = mark_name(prefix, "out")
    marks[exit_mark] = visit.end
    last = pieces[-1]
    add(last.offset + last.duration, 0.0, exit_mark)
    scene = PreparedScene(pieces[-1].end, log.tracks, log.roots, log.time, log.camera, log.placements, pieces, log.backend)
    scene._plan = log.plan
    return scene, marks


def synced_timeline(performance) -> AudioSyncedTimeline:
    """Performance.timeline() with holds bound to the audio."""
    timeline = AudioSyncedTimeline()
    marks: dict[str, float] = {}
    for number, visit in enumerate(performance.visits):
        prefix = f"{performance.slide_names[visit.slide]}#{number}"
        scene, visit_marks = visit_pieces(performance.logs[visit.slide], performance.live_clips[visit.slide], visit, prefix)
        marks |= visit_marks
        clip = AnchoredClip(scene, visit.start, prefix, start_event=mark_name(prefix, "in"))
        clip.timeline = timeline
        timeline.clips.append(clip)
    timeline.audio_clips.append(AudioMarks(performance.audio, name="performance audio", marks=marks))
    timeline.audio_changed()
    timeline._dirty = True
    return timeline
