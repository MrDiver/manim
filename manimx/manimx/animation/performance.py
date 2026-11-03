"""Performance: the record of one run of a presentation (spec "Performance").

A :class:`PerformanceRecorder` watches a :class:`PresentationRunner` and,
when stopped, gives a :class:`Performance`: the visits, the
:class:`PerformanceEvent` list on the presentation clock, each slide's
stamped inputs and how far its clock ran, and the raw microphone audio.

:func:`replay` sends each slide's inputs again on a :class:`VirtualClock`
and advances to where the slide's clock stopped, which rebuilds the live
slides exactly (the inputs are stamped to ticks, so the host's timing
does not matter; see :mod:`.runner`).

Decisions:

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

from .presentation import PerformanceEvent, Visit
from .runner import Input, SceneRunner, VirtualClock

if TYPE_CHECKING:
    from .presentation import Presentation, PresentationRunner

FORMAT = 1
"""Version of the saved file."""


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


@dataclass
class Performance:
    """One run of a presentation (see the module docs)."""

    presentation: str
    visits: list[Visit] = field(default_factory=list)
    events: list[PerformanceEvent] = field(default_factory=list)
    slide_inputs: list[list[tuple[int, str, Any]] | None] = field(default_factory=list)
    """Per slide, its runner's stamped inputs (None: never shown)."""
    local_now: list[float] = field(default_factory=list)
    """Per slide, how far its clock ran."""
    audio: AudioRecording | None = None

    def save(self, path: str | Path) -> None:
        meta = {
            "format": FORMAT,
            "presentation": self.presentation,
            "visits": [asdict(v) for v in self.visits],
            "events": [asdict(e) for e in self.events],
            "slide_inputs": self.slide_inputs,
            "local_now": self.local_now,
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
            if meta["format"] != FORMAT:
                raise ValueError(f"unknown Performance format {meta['format']}")
            audio = None
            if meta["audio_start"] is not None:
                with wave.open(io.BytesIO(archive.read("audio.wav")), "rb") as file:
                    audio = AudioRecording(
                        file.getframerate(), file.getnchannels(), file.getsampwidth(),
                        meta["audio_start"], file.readframes(file.getnframes()),
                    )  # fmt: skip
        return cls(
            presentation=meta["presentation"],
            visits=[Visit(**v) for v in meta["visits"]],
            events=[PerformanceEvent(**e) for e in meta["events"]],
            slide_inputs=[None if s is None else [tuple(i) for i in s] for s in meta["slide_inputs"]],
            local_now=meta["local_now"],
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
        return Performance(
            presentation=f"{presentation.__module__}:{presentation.__qualname__}",
            visits=[Visit(**asdict(v)) for v in runner.visits],
            events=list(runner.events),
            slide_inputs=[None if r is None else [tuple(i) for i in r.inputs] for r in runner.runners],
            local_now=list(runner.local_now),
            audio=self.audio,
        )


def replay(presentation: type[Presentation], performance: Performance) -> list[SceneRunner | None]:
    """Each shown slide rebuilt from its inputs on a VirtualClock, at its clock's end."""
    rebuilt: list[SceneRunner | None] = []
    for slide, inputs, end in zip(presentation().slides(), performance.slide_inputs, performance.local_now, strict=True):
        if inputs is None:
            rebuilt.append(None)
            continue
        runner = SceneRunner(slide, VirtualClock())
        for tick, name, value in inputs:
            runner.send(Input(name, value), tick=tick)
        runner.advance(end)
        rebuilt.append(runner)
    return rebuilt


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
