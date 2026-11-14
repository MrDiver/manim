"""Audio: sounds placed in scenes, mixed per timeline.

A :class:`Sound` is plain sample data (float32, ``(samples, channels)``,
values in [-1, 1]) with its sample rate, loaded from a file or made from
an array. Scene code places sounds like events, at the cursor and
without advancing it (``scene.play_sound``, ``scene.play_wave``, or a
simulation's ``play_wave`` at the simulated time).

Sounds are never retimed: a sound starts at the global time its scene
point is shown, through the clip's time map, and then plays at its own
speed. Slowing a scene down does not lower its pitch; it moves the
starts of its sounds apart.
"""

from __future__ import annotations

import subprocess
import wave
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

DEFAULT_SAMPLE_RATE = 48_000


@dataclass(frozen=True, eq=False)
class Sound:
    samples: np.ndarray
    """float32 ``(count, channels)``, values in [-1, 1]."""
    sample_rate: int

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or samples.shape[1] not in (1, 2):
            raise ValueError(f"sound samples must have shape (count,) or (count, 1 or 2), got {samples.shape}")
        if self.sample_rate <= 0:
            raise ValueError("a sample rate must be positive")
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)

    @classmethod
    def load(cls, path: str | Path) -> Sound:
        """Read a sound file: WAV directly, anything else through the
        decoder (:func:`use_decoder`; ffmpeg by default)."""
        path = Path(path)
        if path.suffix.lower() == ".wav":
            try:
                return _read_wav(path)
            except wave.Error:
                pass  # e.g. float WAV: let the decoder read it
        return _decoder(path)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def as_stereo(self, sample_rate: int) -> np.ndarray:
        """Samples resampled (linearly) to ``sample_rate``, as two channels."""
        samples = self.samples
        if sample_rate != self.sample_rate and len(samples):
            count = max(1, round(len(samples) * sample_rate / self.sample_rate))
            source = np.arange(len(samples)) / self.sample_rate
            target = np.arange(count) / sample_rate
            samples = np.stack([np.interp(target, source, channel) for channel in samples.T], axis=1)
        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        return samples.astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class SoundEvent:
    """A sound placed in a segment."""

    sound: Sound
    time: float
    """Time within the segment."""
    volume: float = 1.0


def mix(
    placed: Iterable[tuple[float, float, Sound, float] | tuple[float, float, Sound, float, float, float]],
    start: float,
    end: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Mix ``(time, skip, sound, volume)`` entries into stereo float32 samples
    for times ``[start, end)``; the first ``skip`` seconds of a sound are
    left out (it was cut): its sample at ``skip`` plays at ``time``,
    nothing of it before. An entry may add ``(fade_in, fade_out)``: seconds
    over which it rises from silence at its start and falls to silence at
    its end (straight in loudness). The result is not clipped."""
    count = max(0, round((end - start) * sample_rate))
    output = np.zeros((count, 2), dtype=np.float32)
    converted: dict[Sound, np.ndarray] = {}  # one sound often plays many times
    for entry in placed:
        time, skip, sound, volume = entry[:4]
        fade_in, fade_out = entry[4:6] if len(entry) == 6 else (0.0, 0.0)
        samples = converted.get(sound)
        if samples is None:
            samples = converted[sound] = sound.as_stereo(sample_rate)
        begin = round((time - start) * sample_rate)  # where sample `offset` plays
        offset = round(skip * sample_rate)
        lo, hi = max(begin, 0), min(begin + len(samples) - offset, count)
        if lo >= hi:
            continue
        part = volume * samples[offset + lo - begin : offset + hi - begin]
        if fade_in > 0.0 or fade_out > 0.0:
            played = np.arange(lo - begin, hi - begin, dtype=np.float32)  # samples since the entry starts
            length = len(samples) - offset
            gain = np.ones(len(played), dtype=np.float32)
            if fade_in > 0.0:
                gain = np.minimum(gain, played / (fade_in * sample_rate))
            if fade_out > 0.0:
                gain = np.minimum(gain, (length - played) / (fade_out * sample_rate))
            part = part * np.clip(gain, 0.0, 1.0)[:, None]
        output[lo:hi] += part
    return output


def write_wav(path: str | Path | BinaryIO, samples: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE, bits: int = 16) -> None:
    """Write samples as 16- or 24-bit PCM WAV (clipped to [-1, 1]) to a
    file path or an open binary file."""
    if bits not in (16, 24):
        raise ValueError(f"WAV files are written with 16 or 24 bits, not {bits}")
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    if bits == 16:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()
    else:  # the low three bytes of each little-endian 32-bit value
        wide = (np.clip(samples, -1.0, 1.0) * (2**23 - 1)).round().astype("<i4")
        pcm = wide.reshape(-1, 1).view(np.uint8)[:, :3].tobytes()
    with wave.open(path if hasattr(path, "write") else str(path), "wb") as file:
        file.setnchannels(samples.shape[1])
        file.setsampwidth(bits // 8)
        file.setframerate(sample_rate)
        file.writeframes(pcm)


def _read_wav(path: Path) -> Sound:
    with wave.open(str(path), "rb") as file:
        width, channels, rate = file.getsampwidth(), file.getnchannels(), file.getframerate()
        data = file.readframes(file.getnframes())
    if width == 1:
        samples = (np.frombuffer(data, np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        raw = np.frombuffer(data, np.uint8).reshape(-1, 3)
        values = (raw[:, 0].astype(np.int32) | raw[:, 1].astype(np.int32) << 8 | raw[:, 2].astype(np.int32) << 16) << 8 >> 8
        samples = values.astype(np.float32) / 2**23
    else:
        dtype = {2: "<i2", 4: "<i4"}[width]
        samples = np.frombuffer(data, dtype).astype(np.float32) / 2 ** (8 * width - 1)
    return Sound(samples.reshape(-1, channels), rate)


def use_decoder(decoder: Callable[[Path], Sound] | None) -> None:
    """Decode sound files other than plain WAV with ``decoder`` from now on
    (None: ffmpeg again). Two exist: ffmpeg in a process (the default),
    and the browser's own decoder where there are no processes (Pyodide,
    apps/editor/browser.py)."""
    global _decoder
    _decoder = decoder or _decode_with_ffmpeg


def _decode_with_ffmpeg(path: Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Sound:
    if not path.exists():
        raise FileNotFoundError(path)
    command = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "-"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {result.stderr.decode(errors='replace').strip()}")
    return Sound(np.frombuffer(result.stdout, "<f4").reshape(-1, 2), sample_rate)


_decoder: Callable[[Path], Sound] = _decode_with_ffmpeg
"""What Sound.load decodes other files with (use_decoder)."""
