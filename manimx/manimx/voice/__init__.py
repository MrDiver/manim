"""Voice: scripts of scenes, their recorded takes and subtitles (ADR-0004).

script.py holds the scripts (a scene's lines as sections, script and audio
words, takes); transcript.py the timed words of a text and its subtitles;
alignment.py times the words of a recording with Whisper.
"""

from .alignment import align, recognize, time_take, transcribe, trim_silence
from .script import Script, Section, Take
from .transcript import Subtitle, Transcript, Word, srt

__all__ = ["Script", "Section", "Subtitle", "Take", "Transcript", "Word", "align", "recognize", "srt", "time_take", "transcribe", "trim_silence"]
