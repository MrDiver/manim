"""Performance: the record of one run of a presentation (spec "Performance").

A :class:`PerformanceRecorder` watches a :class:`PresentationRunner` and,
when stopped, gives a :class:`Performance`: the visits, the
:class:`PerformanceEvent` list on the presentation clock, each visit's
stamped inputs, and the raw microphone audio.

:func:`replay` sends each visit's inputs again on a :class:`VirtualClock`
and advances to where the visit's clock stopped, which rebuilds the live
slides exactly (the inputs are stamped to ticks, so the host's timing
does not matter; see :mod:`.runner`).

Decisions:

* **Inputs per visit** (format 2), because every visit runs its slide
  from the beginning (see :mod:`.presentation`). A format 1 file kept
  one run per slide; loading one gives each visit its slide's inputs and
  its stretch ``[local_start, local_end]`` of that run, so the same
  replay and timeline code reads both.

* **Audio comes from an** :class:`AudioSource` (``start``/``read``/``stop``
  plus its format), so tests feed fixed bytes and the presenting host
  plugs in a microphone (:class:`Microphone`, needs ``sounddevice``).
* **Raw audio stays raw.** The bytes are stored exactly as read, with
  the presentation time of the first sample (``start``); sample ``n`` is
  at ``start + n / sample_rate``. No resampling, no mixing.
* **One file:** a zip (stored, not compressed) holding
  ``performance.json`` and ``audio.wav``. WAV is only a header around
  the same PCM bytes, so any player opens the audio.
* Input values must be JSON values; a tuple comes back as a list.
"""

from __future__ import annotations

import io
import json
import wave
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ..animation.audio import Sound
from .presentation import PerformanceEvent, Visit
from .runner import Input, SceneRunner, VirtualClock
from .timing import AudioClip, Timeline
from .visits import mark_name, visit_scene

if TYPE_CHECKING:
    from ..voice import Transcript
    from .presentation import Presentation, PresentationRunner

FORMAT = 2
"""Version of the saved file (1: inputs per slide, read and converted)."""


class AudioSource(Protocol):
    """Raw PCM from somewhere: ``read`` returns the bytes since the last read."""

    sample_rate: int
    channels: int
    sample_width: int
    """Bytes per sample."""

    def start(self) -> None: ...
    def read(self) -> bytes: ...
    def stop(self) -> None: ...


@dataclass
class AudioRecording:
    """Raw PCM bytes and the presentation time of their first sample."""

    sample_rate: int
    channels: int
    sample_width: int
    start: float
    data: bytes = b""

    def time_of(self, sample: int) -> float:
        """Presentation time of sample (frame) number ``sample``."""
        return self.start + sample / self.sample_rate

    def sound(self) -> Sound:
        """The PCM bytes as a :class:`Sound` (signed for 2 and 4 bytes, unsigned for 1, as in WAV)."""
        kind = {1: np.uint8, 2: np.int16, 4: np.int32}[self.sample_width]
        samples = np.frombuffer(self.data, dtype=kind).astype(np.float32).reshape(-1, self.channels)
        if self.sample_width == 1:
            return Sound((samples - 128.0) / 128.0, self.sample_rate)
        return Sound(samples / float(2 ** (8 * self.sample_width - 1)), self.sample_rate)


@dataclass
class Performance:
    """One run of a presentation (see the module docs)."""

    presentation: str
    slides: int = 0
    """How many slides the presentation had (it plays only with as many)."""
    visits: list[Visit] = field(default_factory=list)
    events: list[PerformanceEvent] = field(default_factory=list)
    visit_inputs: list[list[tuple[int, str, Any]]] = field(default_factory=list)
    """Per visit, its runner's stamped inputs (parallel to :attr:`visits`;
    every visit has its ``local_end``)."""
    audio: AudioRecording | None = None
    logs: list[SceneRunner] | None = field(default=None, compare=False, repr=False)
    """Per visit, the runner that recorded its Log (set by the recorder,
    not saved: a loaded Performance replays each visit instead)."""

    def timeline(self, presentation: type[Presentation] | None = None) -> Timeline:
        """The talk as an ordinary Timeline: one clip per visit, named
        ``<slide>#<visit>`` and placed at the visit's start, and the raw
        audio as an audio clip at its start (see :mod:`.visits`).
        ``presentation`` is needed only when the Logs are not at hand."""
        if self.logs is None:
            if presentation is None:
                raise ValueError("a loaded Performance needs its Presentation class to rebuild the slides")
            self.logs = replay(presentation, self)
        timeline = Timeline()
        marks: dict[str, float] = {}
        for number, visit in enumerate(self.visits):
            runner = self.logs[number]
            name = f"{type(runner.scene).__name__}#{number}"
            assert visit.local_end is not None  # the recorder closes the last visit
            scene, visit_marks = visit_scene(runner, visit, visit.local_end, name)
            clip = timeline.add(scene, start=visit.start, name=name)
            clip.start_event = mark_name(name, "in")
            marks |= visit_marks
        if self.audio is not None:  # the marks are seconds of the recording
            seconds = {event: time - self.audio.start for event, time in marks.items()}
            timeline.audio_clips.append(AudioClip(self.audio.sound(), start=self.audio.start, name="performance audio", marks=seconds))
            timeline.audio_changed()
        else:
            for event, time in marks.items():
                timeline.fire(event, time)
        return timeline

    def transcript(self, model: str | None = None, language: str | None = None) -> Transcript:
        """What was said (``voice.transcribe``), timed on the presentation clock."""
        from ..voice import Transcript, Word, transcribe

        if self.audio is None:
            raise ValueError("this Performance has no audio")
        heard = transcribe(self.audio.sound(), language=language) if model is None else transcribe(self.audio.sound(), model=model, language=language)
        shift = self.audio.start
        return Transcript(heard.text, tuple(Word(word.text, word.start + shift, word.end + shift) for word in heard.words))

    def save(self, path: str | Path) -> None:
        meta = {
            "format": FORMAT,
            "presentation": self.presentation,
            "slides": self.slides,
            "visits": [asdict(v) for v in self.visits],
            "events": [asdict(e) for e in self.events],
            "visit_inputs": self.visit_inputs,
            "audio_start": None if self.audio is None else self.audio.start,
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("performance.json", json.dumps(meta))
            if self.audio is not None:
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as file:
                    file.setnchannels(self.audio.channels)
                    file.setsampwidth(self.audio.sample_width)
                    file.setframerate(self.audio.sample_rate)
                    file.writeframes(self.audio.data)
                archive.writestr("audio.wav", buffer.getvalue())

    @classmethod
    def load(cls, path: str | Path) -> Performance:
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("performance.json"))
            if meta["format"] not in (1, FORMAT):
                raise ValueError(f"unknown Performance format {meta['format']}")
            audio = None
            if meta["audio_start"] is not None:
                with wave.open(io.BytesIO(archive.read("audio.wav")), "rb") as file:
                    audio = AudioRecording(
                        file.getframerate(), file.getnchannels(), file.getsampwidth(),
                        meta["audio_start"], file.readframes(file.getnframes()),
                    )  # fmt: skip
        visits = [Visit(**v) for v in meta["visits"]]
        if meta["format"] == 1:  # one run per slide: each visit is a stretch of its slide's run
            for visit in visits:
                if visit.local_end is None:
                    visit.local_end = meta["local_now"][visit.slide]
            inputs = [meta["slide_inputs"][visit.slide] for visit in visits]
            slides = len(meta["slide_inputs"])
        else:
            inputs, slides = meta["visit_inputs"], meta["slides"]
        return cls(
            presentation=meta["presentation"],
            slides=slides,
            visits=visits,
            events=[PerformanceEvent(**e) for e in meta["events"]],
            visit_inputs=[[tuple(i) for i in s] for s in inputs],
            audio=audio,
        )


class PerformanceRecorder:
    """Records ``runner`` (and ``audio``, when given) from now until :meth:`stop`."""

    def __init__(self, runner: PresentationRunner, audio: AudioSource | None = None) -> None:
        self.runner = runner
        self.source = audio
        self.audio: AudioRecording | None = None
        if audio is not None:
            audio.start()
            self.audio = AudioRecording(audio.sample_rate, audio.channels, audio.sample_width, runner.now)

    def poll(self) -> None:
        """Take the audio read since the last poll."""
        if self.source is not None and self.audio is not None:
            self.audio.data += self.source.read()

    def stop(self) -> Performance:
        self.poll()
        if self.source is not None:
            self.source.stop()
        runner = self.runner
        presentation = runner.presentation
        visits = [Visit(**asdict(v)) for v in runner.visits]
        if visits[-1].local_end is None:  # the visit still running ends here
            visits[-1].end, visits[-1].local_end = runner.now, runner.local
        return Performance(
            presentation=f"{presentation.__module__}:{presentation.__qualname__}",
            slides=len(runner.slides),
            visits=visits,
            events=list(runner.events),
            visit_inputs=[[tuple(i) for i in r.inputs] for r in runner.visit_runners],
            audio=self.audio,
            logs=list(runner.visit_runners),
        )


def replay_visit(presentation: type[Presentation], performance: Performance, number: int, until: float | None = None) -> SceneRunner:
    """Visit ``number`` rebuilt from its inputs on a VirtualClock, at its
    clock's end (or ``until``, sending only the inputs up to then)."""
    slides = presentation().slides()
    if len(slides) != performance.slides:
        raise ValueError(f"this talk was recorded with {performance.slides} slides, but {presentation.__name__} now has {len(slides)}; a recording plays only with the slides it was recorded on")
    visit = performance.visits[number]
    end = visit.local_end if until is None else until
    assert end is not None
    runner = SceneRunner(slides[visit.slide], VirtualClock())
    for tick, name, value in performance.visit_inputs[number]:
        if tick * runner.dt <= end + 1e-9:
            runner.send(Input(name, value), tick=tick)
    runner.advance(end)
    return runner


def replay(presentation: type[Presentation], performance: Performance) -> list[SceneRunner]:
    """Every visit rebuilt from its inputs (:func:`replay_visit`)."""
    return [replay_visit(presentation, performance, number) for number in range(len(performance.visits))]


class Microphone:
    """The default input device through ``sounddevice`` (16-bit PCM)."""

    sample_width = 2

    def __init__(self, sample_rate: int = 48000, channels: int = 1) -> None:
        try:
            import sounddevice
        except ImportError as error:
            raise RuntimeError("recording audio needs the sounddevice package (pip install sounddevice)") from error
        self.sample_rate, self.channels = sample_rate, channels
        self._chunks: list[bytes] = []
        self._stream = sounddevice.RawInputStream(
            samplerate=sample_rate, channels=channels, dtype="int16",
            callback=lambda data, frames, time, status: self._chunks.append(bytes(data)),
        )  # fmt: skip

    def start(self) -> None:
        self._stream.start()

    def read(self) -> bytes:
        chunks, self._chunks = self._chunks, []
        return b"".join(chunks)

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()


__all__ = ["AudioRecording", "AudioSource", "Microphone", "Performance", "PerformanceRecorder", "replay"]
