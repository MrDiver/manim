"""Timing: placing scene clips on the global timeline and resolving events.

Section 6 of docs/animation_engine_design.md. A :class:`Timeline` holds
clips (prepared scenes placed at a global start time) and event times.
Each clip's *time map* says which compiled scene time is shown at which
global time. It is made of one :class:`MonotoneMap` per segment, with holds
in between:

* the first segment starts at the clip's start;
* a later segment starts at the time of the event it waits for, or when
  the previous segment ends if that is later (a click that arrives early
  is queued);
* inside a segment, time runs at the segment's scale, slowed down or sped
  up inside slow-motion ranges, and is fitted smoothly (PCHIP) through
  every *retime* whose event is known, so each retime happens exactly at its
  event (for example a spoken word);
* a *cut* trims the clip to a range of its playing time; segments outside
  it are skipped and their emits do not fire.

Events come from :meth:`Timeline.fire` (a fixed time, an editor, a
presenter's click), from audio marks, from scenes' ``emit`` calls, whose
global time depends on their own segment's time map, and from a clip's
own events (ADR-0004): fixed at a second of the clip, or coupled to a
word of its scene's script (by hand, or by name), whose time is the
word's on the track that counts. A clip's own events are seen only by
that clip. Everything is resolved together by iterating to a fixed
point.

Editing (adding clips, firing events, changing a clip) resolves
leniently, so clips can be added in any order. :meth:`Timeline.resolve` is
the strict check an offline render runs: it rejects events that never
fire (including cycles) and retimes that would make time run backwards. In
live mode (a running presentation) segments waiting for unfired events
hold until they fire.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..robjects import ViewState
from ..robjects import RGroup, new_uid
from ..animation.audio import DEFAULT_SAMPLE_RATE, Sound, mix
from ..animation.scene import PreparedScene, Segment
from .time_map import MonotoneMap

if TYPE_CHECKING:
    from ..voice.script import Script
    from ..voice.transcript import Subtitle

NEVER = float("inf")
"""Start time of a segment whose event has not fired (yet)."""

_MAX_PASSES = 10_000


class UnresolvedEvents(ValueError):
    """Events that segments wait for but nothing fires (or that form a cycle)."""


class InvalidRetime(ValueError):
    """A retime whose event would make the scene's time run backwards."""


@dataclass(frozen=True, slots=True)
class Ramp:
    """Play the scene ``factor`` times slower between two playing times
    (factor 0.5 plays it twice as fast)."""

    start: float
    end: float
    factor: float

    def __post_init__(self) -> None:
        if self.end <= self.start or self.factor <= 0.0:
            raise ValueError("a ramp needs start < end and a positive factor")


@dataclass(eq=False)
class SegmentTiming:
    """Where one segment of a clip landed on the global timeline."""

    index: int
    start: float
    end: float
    compiled_start: float
    compiled_end: float
    map: MonotoneMap | None
    """Global -> compiled time; None for segments of zero length."""

    def compiled_at(self, t: float) -> float:
        if self.map is None:
            return self.compiled_start
        return self.map(t)

    def global_at(self, compiled: float) -> float:
        if self.map is None:
            return self.start
        return self.map.inverse(compiled)

    def key(self) -> tuple:
        knots = () if self.map is None else (tuple(self.map.x), tuple(self.map.y))
        return (self.start, self.end, knots)


@dataclass(eq=False)
class Clip:
    """A prepared scene placed on the global timeline.

    When: its ``start``, its cut and its time map. Its ``layer`` orders
    clips that play at the same time: each clip is rendered through its
    scene's camera, and higher layers are drawn over lower ones (equal
    layers in the order the clips were added).

    Changing a clip's timing (``cut``, ``slow_motion``, ``bind_cue``,
    ``set_scale``) marks its timeline for re-resolution. Editing methods
    return the clip, so they chain.
    """

    scene: PreparedScene
    start: float = 0.0
    name: str = ""
    layer: int = 0
    uid: int = field(default_factory=new_uid, init=False, repr=False)
    """Render identity of the clip's group, the same in every snapshot."""
    scales: dict[int, float] = field(default_factory=dict)
    """Time scale per segment index (default 1: real time; 2: half speed)."""
    ramps: list[Ramp] = field(default_factory=list)
    script: Script | None = None
    """Its scene's script (ADR-0004): sections and takes, in seconds from the clip's start."""
    take_sounds: dict[str, Sound] = field(default_factory=dict)
    """The sound of each of the script's takes, by take id."""
    fixed_events: dict[str, float] = field(default_factory=dict)
    """Its own events at a fixed second from the clip's start."""
    coupled_events: dict[str, tuple[str, int]] = field(default_factory=dict)
    """Its own events coupled to a script word: (section id, word index)."""
    couple_by_name: bool = True
    """Every other event a script word has the name of (``square``,
    ``square.2``) is coupled to that word."""
    _own: dict[str, float] | None = field(default=None, init=False, repr=False)
    """:meth:`own_events` as of the last resolve."""
    cut_in: float | None = None
    cut_out: float | None = None
    """Cut range in playing time (None: from the start / to the end)."""
    timings: list[SegmentTiming | None] = field(default_factory=list, init=False)
    """Per segment: its timing, or None if skipped by the cut or not resolved."""
    timeline: Timeline | None = field(default=None, init=False, repr=False)
    camera: str | None = None
    """The name of the scene camera the clip shows (None: the one the
    scene's ``active_camera`` names, i.e. its ``cut_to`` cuts)."""
    start_event: str | None = None
    """An event the clip starts at, ``offset`` seconds after it (such as a
    visit's entry audio mark); while it is unknown, ``start`` is used."""
    offset: float = 0.0
    """Seconds from ``start_event`` to the clip's start."""

    # -- editing ------------------------------------------------------------

    def cut(self, start: float | None = None, end: float | None = None) -> Clip:
        """Trim the clip to playing times ``[start, end]``."""
        if start is not None and end is not None and end <= start:
            raise ValueError("a cut needs start < end")
        self.cut_in, self.cut_out = start, end
        return self._changed()

    def slow_motion(self, start: float, end: float, factor: float) -> Clip:
        """Play playing times ``[start, end]`` ``factor`` times slower."""
        self.ramps.append(Ramp(start, end, factor))
        return self._changed()

    def set_script(self, script: Script | None, take_sounds: dict[str, Sound] | None = None) -> Clip:
        """Its scene's script now (and its takes' sounds)."""
        self.script = script
        self.take_sounds = dict(take_sounds or {})
        return self._changed()

    def set_events(self, fixed: dict[str, float], coupled: dict[str, tuple[str, int]], by_name: bool = True) -> Clip:
        """Its own events: fixed (seconds from the clip's start) and coupled to script words."""
        self.fixed_events, self.coupled_events, self.couple_by_name = dict(fixed), dict(coupled), by_name
        return self._changed()

    def own_events(self) -> dict[str, float]:
        """Its own events, in seconds from the clip's start: fixed ones,
        coupled ones (a word gone from the script: left out), then the
        words' names when coupling by name."""
        events = dict(self.fixed_events)
        script = self.script
        if script is None:
            return events
        ids = {section.id for section in script.sections}
        for name, (section, index) in self.coupled_events.items():
            if name not in events and section in ids and 0 <= index < len(script.section(section).script_words):
                events[name] = script.word_time(section, index)
        if self.couple_by_name:
            for name, (section, index) in script.word_names().items():
                events.setdefault(name, script.word_time(section, index))
        return events

    def move(self, start: float) -> Clip:
        """Start the clip at global time ``start`` (a clip that starts at an
        event keeps the new distance to it as its ``offset``)."""
        if self.start_event is not None:
            self.offset += float(start) - self.start  # self.start is placed at the event
        self.start = float(start)
        return self._changed()

    def set_layer(self, layer: int) -> Clip:
        """Draw the clip over clips of lower layers."""
        self.layer = int(layer)
        return self._changed()

    def set_speed(self, speed: float) -> Clip:
        """Play every segment ``speed`` times as fast (0.5: slow motion)."""
        if speed <= 0.0:
            raise ValueError("a clip's speed must be positive")
        self.scales = dict.fromkeys(range(len(self.scene.segments)), 1.0 / speed)
        return self._changed()

    def replace_scene(self, scene: PreparedScene) -> Clip:
        """Show ``scene`` instead (the same scene prepared again after its
        file changed); start, cut, layer and speed stay."""
        speeds = set(self.scales.values())
        self.scene = scene
        self.timings = []
        if len(speeds) == 1:  # one speed for the whole clip: the new segments get it too
            self.scales = dict.fromkeys(range(len(scene.segments)), speeds.pop())
        return self._changed()

    def set_scale(self, segment: int, scale: float) -> Clip:
        if scale <= 0.0:
            raise ValueError("a segment's scale must be positive")
        self.scales[segment] = scale
        return self._changed()

    def _changed(self) -> Clip:
        if self.timeline is not None:
            self.timeline._dirty = True
        return self

    def _get_start(self) -> float:
        """A clip that starts at an event is placed there on resolve, so
        reading ``start`` resolves its timeline first: it is never stale."""
        if self.start_event is not None and self.timeline is not None:
            self.timeline._ensure_resolved()
        return self._start

    def _set_start(self, start: float) -> None:
        self._start = start

    # -- queries ------------------------------------------------------------

    def still(self, at: float, global_time: float | None = None) -> RGroup:
        """The clip's render state at playing time ``at``: a still frame,
        independent of the clip's start, cut and time map. ``global_time`` (for idle motion) defaults to ``at``.
        """
        compiled = self.scene.compiled_time_at(at)
        return self.scene.plan.state_at(compiled, global_time=at if global_time is None else global_time, uid=self.uid)

    @property
    def segment_starts(self) -> list[float]:
        """Global start per segment (NEVER if skipped or not yet placed)."""
        if self.timeline is not None:
            self.timeline._ensure_resolved()
        return [NEVER if timing is None else timing.start for timing in self.timings]

    @property
    def end(self) -> float:
        """Global end time (NEVER while a segment waits for an unfired event)."""
        if self.timeline is not None:
            self.timeline._ensure_resolved()
        included = [timing for timing in self.timings if timing is not None]
        if not included or len(included) < self._included_count():
            return NEVER
        return included[-1].end

    def compiled_time(self, t: float) -> float | None:
        """The clip's compiled time at global time ``t``, or None outside it.

        Inside a segment, the segment's time map applies; between segments
        the clip holds at the end of the previous one.
        """
        if self.timeline is not None:
            self.timeline._ensure_resolved()  # before reading the timings
        included = [timing for timing in self.timings if timing is not None]
        if not included or t < included[0].start or t > self.end:
            return None
        index = max(0, bisect.bisect_right([timing.start for timing in included], t) - 1)
        timing = included[index]
        if t >= timing.end:
            return timing.compiled_end  # holding until the next segment
        return timing.compiled_at(t)

    def global_time(self, compiled: float) -> float | None:
        """The global time at which the clip shows compiled time
        ``compiled``, or None where the cut or an unfired event skips it."""
        if self.timeline is not None:
            self.timeline._ensure_resolved()
        for timing in self.timings:
            if timing is not None and timing.compiled_start <= compiled <= timing.compiled_end:
                return timing.global_at(compiled)
        return None

    def placed_sounds(self) -> list[tuple[float, float, Sound, float]]:
        """``(global time, skip, sound, volume)`` of the clip's sounds.

        A sound starts at the global time its scene point is shown and
        then plays at its own speed (time maps never change pitch). Sounds
        in skipped segments or after the cut's end are left out; a sound
        that started before the cut's start plays on from where the cut
        enters it.
        """
        if self.timeline is not None:
            self.timeline._ensure_resolved()
        placed = []
        if self.script is not None:
            for take in self.script.takes:  # the voice-over: from the clip's start, whole
                sound = self.take_sounds.get(take.id)
                if sound is not None:
                    begin = self._start + take.start
                    placed.append((max(begin, 0.0), take.offset + max(0.0, -begin), sound, 1.0))
        for timing, segment in zip(self.timings, self.scene.segments, strict=True):
            compiled = self._compiled_range(segment)
            if timing is None or compiled is None:
                continue
            for event in segment.sounds:
                at = segment.offset + event.time
                if at > compiled[1]:
                    continue
                if at < compiled[0]:
                    placed.append((timing.start, compiled[0] - at, event.sound, event.volume))
                else:
                    placed.append((timing.global_at(at), 0.0, event.sound, event.volume))
        return placed

    def subtitles(self) -> list[Subtitle]:
        """Its script's subtitles, in global time."""
        from ..voice.transcript import Subtitle

        if self.script is None:
            return []
        start = self.start
        return [Subtitle(start + subtitle.start, start + subtitle.end, subtitle.text) for subtitle in self.script.subtitles()]

    def _compiled_range(self, segment: Segment) -> tuple[float, float] | None:
        """The part of ``segment`` inside the cut, in compiled time."""
        first = 0.0 if self.cut_in is None else self.cut_in - segment.play_offset
        last = segment.duration if self.cut_out is None else self.cut_out - segment.play_offset
        first, last = max(first, 0.0), min(last, segment.duration)
        if last < first or (last == first and segment.duration > 0.0):
            return None
        return segment.offset + first, segment.offset + last

    def _included_count(self) -> int:
        return sum(1 for segment in self.scene.segments if self._compiled_range(segment) is not None)


# ``start`` stays a dataclass field (``Clip(scene, start=...)``); set after
# the class, the property takes over reads and writes, and the generated
# __init__ (which keeps the field's default) writes through it.
Clip.start = property(Clip._get_start, Clip._set_start)  # type: ignore[assignment,method-assign]


@dataclass(eq=False)
class AudioClip:
    """A sound placed on the timeline's audio tracks, outside any scene
    (music, a recorded talk): it plays from ``start`` at its own speed,
    ``cut_in`` to ``cut_out`` seconds of the sound. (A scene's voice-over
    is its script's takes, played by its clip: ADR-0004.)"""

    sound: Sound
    start: float = 0.0
    track: int = 0
    cut_in: float | None = None
    cut_out: float | None = None
    volume: float = 1.0
    name: str = ""
    fade_in: float = 0.0
    """Seconds over which it rises from silence at its start."""
    fade_out: float = 0.0
    """Seconds over which it falls to silence at its end."""
    marks: dict[str, float] = field(default_factory=dict)
    """Audio marks: event name -> second of the sound (a click during a
    recorded talk). They are events where that second plays."""

    @property
    def source_length(self) -> float:
        """Seconds of the sound."""
        return self.sound.duration

    @property
    def length(self) -> float:
        """Seconds the clip plays."""
        cut_in = self.cut_in or 0.0
        cut_out = self.source_length if self.cut_out is None else min(self.cut_out, self.source_length)
        return max(0.0, cut_out - cut_in)

    @property
    def end(self) -> float:
        return self.start + self.length

    def global_time(self, seconds: float) -> float | None:
        """The global time of second ``seconds`` of the sound, None if cut away."""
        cut_in = self.cut_in or 0.0
        if not cut_in <= seconds <= cut_in + self.length:
            return None
        return self.start + seconds - cut_in

    def events(self) -> dict[str, float]:
        """The global times of its audio marks that it plays."""
        events = {}
        for event, seconds in self.marks.items():
            time = self.global_time(seconds)
            if time is not None:
                events[event] = time
        return events

    def placed(self) -> tuple[float, float, Sound, float, float, float]:
        """``(global time, skip, sound, volume, fade in, fade out)``, as :func:`mix` takes it."""
        sound = self.sound
        if self.cut_out is not None:
            sound = Sound(sound.samples[: round(self.cut_out * sound.sample_rate)], sound.sample_rate)
        return (self.start, self.cut_in or 0.0, sound, self.volume, self.fade_in, self.fade_out)


@dataclass
class Track:
    """How a track of the timeline plays: its name, and whether it is
    shown, heard and how loud. Scene tracks are the clips' layers, audio
    tracks the sound files' tracks; all mute and solo (a scene track's
    sounds are its scenes' play_sound calls and voice-overs)."""

    name: str = ""
    hidden: bool = False
    """Scene tracks: their clips are not drawn."""
    locked: bool = False
    """Not edited in the preview (it only guards against slips)."""
    muted: bool = False
    solo: bool = False
    """Some tracks solo: only those are heard."""
    volume: float = 1.0


_DEFAULT_TRACK = Track()

TRACK_NAMES = {"scenes": "Video", "audio": "Audio"}
"""What a track of each kind is called until it is named."""


@dataclass(eq=False)
class Timeline:
    """Clips on one global timeline, with their events, and the audio
    clips on its audio tracks."""

    clips: list[Clip] = field(default_factory=list)
    audio_clips: list[AudioClip] = field(default_factory=list)
    """Sounds on the audio tracks. Their audio marks are events: call
    :meth:`audio_changed` after changing the list or a clip in it."""
    events: dict[str, float] = field(default_factory=dict)
    """Events with a time set directly (fixed, or fired by a presenter)."""
    scene_tracks: dict[int, Track] = field(default_factory=dict)
    """Per layer, how its track plays (missing: as a default Track)."""
    audio_tracks: dict[int, Track] = field(default_factory=dict)
    """Per audio track, how it plays (missing: as a default Track)."""
    live: bool = False
    """Live mode: unfired events hold instead of being an error."""
    uid: int = field(default_factory=new_uid, init=False, repr=False)
    """Render identity of the root group of :meth:`state_at`."""
    _dirty: bool = field(default=True, repr=False)

    def add(
        self,
        scene: PreparedScene,
        start: float = 0.0,
        name: str = "",
        scales: dict[int, float] | None = None,
        layer: int = 0,
        camera: str | None = None,
    ) -> Clip:
        """Place ``scene`` at global time ``start``, seen through the
        camera named ``camera`` (None: follow the scene's cuts).

        Several clips may show one prepared scene (a multicam): each clip
        evaluates and snapshots its scene in one step, so they never see
        each other's state.
        """
        clip = Clip(scene, start, name or f"clip-{len(self.clips)}", layer=layer, scales=dict(scales or {}), camera=camera)
        clip.timeline = self
        self.clips.append(clip)
        self._dirty = True
        return clip

    def remove(self, clip: Clip) -> None:
        """Take ``clip`` off the timeline."""
        self.clips.remove(clip)
        clip.timeline = None
        self._dirty = True

    def insert(self, index: int, clip: Clip) -> None:
        """Put a removed ``clip`` back at position ``index`` (an undo)."""
        if clip.timeline is not None:
            raise ValueError("this clip is on a timeline already")
        clip.timeline = self
        self.clips.insert(index, clip)
        self._dirty = True

    def fire(self, event: str, time: float) -> None:
        """Set the time of ``event`` (a presenter's click, or a fixed time)."""
        self.events[event] = time
        self._dirty = True

    def audio_changed(self) -> None:
        """The audio clips changed: their marks' events move with them."""
        self._dirty = True

    def word_events(self) -> dict[str, float]:
        """The events of every audio mark (the first audio clip with an
        event decides its time).

        An audio mark whose second was cut away from every clip snaps to
        the join: the end of the clip that keeps the sound just before it
        (the click happened during the removed talk), else the start of
        the one just after it."""
        events: dict[str, float] = {}
        for audio in self.audio_clips:
            for event, time in audio.events().items():
                events.setdefault(event, time)
        for audio in self.audio_clips:
            for event, seconds in audio.marks.items():
                if event in events:
                    continue
                kept = [(a.cut_in or 0.0, a) for a in self.audio_clips if a.marks.get(event) == seconds]
                before = [(cut_in + a.length, a.end) for cut_in, a in kept if cut_in + a.length <= seconds]
                after = [(cut_in, a.start) for cut_in, a in kept if cut_in >= seconds]
                if before:
                    events[event] = max(before)[1]
                elif after:
                    events[event] = min(after)[1]
        return events

    def subtitles(self) -> list[Subtitle]:
        """Every clip's script subtitles, by time."""
        self._ensure_resolved()
        return sorted((subtitle for clip in self.clips for subtitle in clip.subtitles()), key=lambda subtitle: subtitle.start)

    def unfire(self, event: str) -> None:
        """Forget the time set for ``event``: clips waiting for it wait again."""
        if self.events.pop(event, None) is not None:
            self._dirty = True

    def event_times(self) -> dict[str, float]:
        """The time of every event known so far: set (:meth:`fire`), marked
        (:meth:`word_events`) or emitted by a placed segment (not the
        clips' own events: see :meth:`Clip.own_events`). Unlike
        :meth:`resolve`, never raises for events that do not fire."""
        return self._resolve(strict=False)

    def resolve(self) -> dict[str, float]:
        """Resolve all timing; returns the event times.

        Outside live mode, raises :class:`UnresolvedEvents` if a segment
        waits for an event that never fires, and :class:`InvalidRetime` if a
        retime's event would make time run backwards.
        """
        return self._resolve(strict=not self.live)

    # -- queries ------------------------------------------------------------

    @property
    def duration(self) -> float:
        self._ensure_resolved()
        ends = [clip.end for clip in self.clips if clip.end != NEVER] + [audio.end for audio in self.audio_clips]
        return max(ends, default=0.0)

    def frame_at(self, t: float) -> tuple[ViewState, ...]:
        """What the frame at global time ``t`` shows: one view per active
        clip, its render state with its scene's camera, in layer order
        (lowest first; equal layers in the order the clips were added).
        The renderer draws each view over the ones before it.
        """
        self._ensure_resolved()
        views = []
        for clip in sorted(self.clips, key=lambda clip: clip.layer):  # stable
            if self.scene_tracks.get(clip.layer, _DEFAULT_TRACK).hidden:
                continue
            compiled = clip.compiled_time(t)
            if compiled is not None:
                views.append(clip.scene.plan.frame_at(compiled, global_time=t, uid=clip.uid, camera=clip.camera))
        return tuple(views)

    def state_at(self, t: float) -> RGroup:
        """The render states of :meth:`frame_at` in one group, one child per
        active clip (without their cameras).
        """
        return RGroup(children=[view.root for view in self.frame_at(t)], uid=self.uid)

    def audio(self, start: float = 0.0, end: float | None = None, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Every clip's sounds and the audio clips mixed on the global timeline, stereo float32
        for ``[start, end)`` (default: the whole timeline)."""
        soloing = any(track.solo for _, track in self.tracks())

        def heard(track: Track) -> float:
            """How loud a track is heard: 0 when muted, or when others solo."""
            return 0.0 if track.muted or (soloing and not track.solo) else track.volume

        placed = []
        for (kind, index), entries in self.sounds_by_track().items():
            loudness = heard(self.track(kind, index))
            placed += [(entry[0], entry[1], entry[2], entry[3] * loudness, *entry[4:]) for entry in entries]
        return mix([entry for entry in placed if entry[3] > 0.0], start, self.duration if end is None else end, sample_rate)

    def stems(self, start: float = 0.0, end: float | None = None, sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict[tuple[str, int], np.ndarray]:
        """Per track that sounds, ``(kind, index)`` to its sounds mixed like
        :meth:`audio` mixes them, at the track's volume but with mute and
        solo left out: every track is there for an audio program to mute
        (see manimx.drivers.session)."""
        end = self.duration if end is None else end
        order = list(TRACK_NAMES)  # as the preview shows them: video, then audio tracks
        tracks = sorted(self.sounds_by_track().items(), key=lambda item: (order.index(item[0][0]), item[0][1]))
        stems = {}
        for key, entries in tracks:
            volume = self.track(*key).volume
            stems[key] = mix([(entry[0], entry[1], entry[2], entry[3] * volume, *entry[4:]) for entry in entries], start, end, sample_rate)
        return stems

    def sounds_by_track(self) -> dict[tuple[str, int], list[tuple]]:
        """``(kind, index)`` (kind "scenes" or "audio") to the
        sounds on that track, as :func:`~manimx.animation.audio.mix` entries
        with their clips' volume and fades but not the track's."""
        by_track: dict[tuple[str, int], list[tuple]] = {}
        for clip in self.clips:
            sounds = clip.placed_sounds()
            if sounds:
                by_track.setdefault(("scenes", clip.layer), []).extend(sounds)
        for audio in self.audio_clips:
            by_track.setdefault(("audio", audio.track), []).append(audio.placed())
        return by_track

    def track(self, kind: str, index: int) -> Track:
        """How track ``index`` of ``kind`` ("scenes" or "audio") plays."""
        tracks = {"scenes": self.scene_tracks, "audio": self.audio_tracks}[kind]
        return tracks.get(index, _DEFAULT_TRACK)

    def tracks(self) -> Iterable[tuple[tuple[str, int], Track]]:
        """Every track with settings of its own, as ``((kind, index), track)``."""
        for kind, tracks in (("scenes", self.scene_tracks), ("audio", self.audio_tracks)):
            for index, track in tracks.items():
                yield (kind, index), track

    def track_name(self, kind: str, index: int) -> str:
        """A track's name: its own, or Video n, Audio n as the preview shows it."""
        return self.track(kind, index).name or f"{TRACK_NAMES[kind]} {index + 1}"

    def segments(self) -> Iterable[tuple[Clip, int, float, float]]:
        """``(clip, segment index, global start, global end)`` of every
        placed segment, for display."""
        self._ensure_resolved()
        for clip in self.clips:
            for timing in clip.timings:
                if timing is not None:
                    yield clip, timing.index, timing.start, timing.end

    # -- resolution ---------------------------------------------------------

    def _ensure_resolved(self) -> None:
        if self._dirty:
            self._resolve(strict=False)

    def _resolve(self, strict: bool) -> dict[str, float]:
        """Iterate segment timings and event times to a fixed point.

        Each pass places the segments whose events are known and fits their
        maps through the retimes whose events are known; emits of placed
        segments may reveal events for the next pass. Values only settle
        from "unknown" towards their final values, so this terminates.
        """
        for clip in self.clips:
            clip.timings = [None] * len(clip.scene.segments)
            clip._own = clip.own_events()  # seconds from the clip's start, read once per resolve
        known = self.word_events() | self.events
        for _ in range(_MAX_PASSES):
            changed = False
            for clip in self.clips:
                changed |= self._place(clip, known, strict)
            if not changed:
                break
        if strict:
            missing = sorted(
                {
                    segment.waits_for
                    for clip in self.clips
                    for index, segment in enumerate(clip.scene.segments)
                    if segment.waits_for
                    and clip.timings[index] is None
                    and clip._compiled_range(segment) is not None
                    and segment.waits_for not in known
                    and segment.waits_for not in (clip._own or {})
                }
            )
            if missing:
                raise UnresolvedEvents(f"events never fire (missing or waiting on each other): {missing}")
        self._dirty = False
        return known

    def _place(self, clip: Clip, known: dict[str, float], strict: bool) -> bool:
        """Place ``clip``'s segments with the events known so far."""
        changed = False
        if clip.start_event is not None and clip.start_event in known:
            clip._start = known[clip.start_event] + clip.offset
        own = clip._own if clip._own is not None else clip.own_events()
        seen = {**known, **{name: clip._start + time for name, time in own.items()}} if own else known
        previous_end: float | None = None
        for index, segment in enumerate(clip.scene.segments):
            compiled = clip._compiled_range(segment)
            if compiled is None:
                continue  # outside the cut
            if previous_end is None:
                start = clip._start  # the first segment inside the cut (not the resolving read)
            elif segment.waits_for is not None and segment.waits_for in seen:
                start = max(seen[segment.waits_for], previous_end)
            elif segment.offline is not None and not self.live:
                start = previous_end + segment.offline  # an unclicked click: a wait offline
            else:
                break  # waits for an event that has not fired (yet)
            timing = _segment_timing(clip, index, segment, start, compiled, seen, strict)
            old = clip.timings[index]
            if old is None or old.key() != timing.key():
                clip.timings[index] = timing
                changed = True
            for emit in segment.emits:
                at = segment.offset + emit.time
                if not compiled[0] <= at <= compiled[1]:
                    continue  # cut away
                time = timing.global_at(at)
                if emit.event not in self.events and known.get(emit.event, NEVER) > time:
                    known[emit.event] = time  # the earliest emit wins
                    if seen is not known:
                        seen[emit.event] = time
                    changed = True
            previous_end = timing.end
        return changed


def _segment_timing(
    clip: Clip,
    index: int,
    segment: Segment,
    start: float,
    compiled: tuple[float, float],
    known: dict[str, float],
    strict: bool,
) -> SegmentTiming:
    """Fit one segment's time map from its start, ramps and retimes."""
    first, last = compiled
    if last == first:
        return SegmentTiming(index, start, start, first, last, None)
    scale = clip.scales.get(index, 1.0)

    def to_compiled(playing: float) -> float:
        return segment.offset + playing - segment.play_offset

    # Speed changes at ramp edges (compiled time -> slowdown factor).
    edges: dict[float, None] = {}
    ramps = [(to_compiled(r.start), to_compiled(r.end), r.factor) for r in clip.ramps]
    for ramp_start, ramp_end, _ in ramps:
        for edge in (ramp_start, ramp_end):
            if first < edge < last:
                edges[edge] = None

    def factor_at(position: float) -> float:
        """Slowdown of the stretch starting at ``position``."""
        result = 1.0
        for ramp_start, ramp_end, factor in ramps:
            if ramp_start <= position < ramp_end:
                result *= factor
        return result

    retimes = {
        segment.offset + retime.time: known[retime.name]
        for retime in segment.retimes
        if retime.name in known and first < segment.offset + retime.time < last
    }

    knots_x, knots_y = [start], [first]
    for position in sorted({*edges, *retimes}):
        if position in retimes:
            time = retimes[position]
            if time <= knots_x[-1]:
                if strict:
                    raise InvalidRetime(f"retime at scene time {position} of {clip.name} would make time run backwards")
                continue
        else:
            time = knots_x[-1] + (position - knots_y[-1]) * scale * factor_at(knots_y[-1])
        knots_x.append(time)
        knots_y.append(position)
    end = knots_x[-1] + (last - knots_y[-1]) * scale * factor_at(knots_y[-1])
    knots_x.append(end)
    knots_y.append(last)
    return SegmentTiming(index, start, end, first, last, MonotoneMap(knots_x, knots_y))
