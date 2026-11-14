"""Scripts: what is said over a scene, planned first, recorded later (ADR-0004).

A script belongs to one scene and is a text file of the project,
``scripts/<Scene>.txt``. Each line is a *segment*; on the timeline it is a
*section*: a group of words placed from the start of the scene's clip,
moved and resized as one.

    Everything in this animation is timed by my voice.
    Every flash, every circle, every square.

Next to the text, ``scripts/<Scene>.json`` keeps what the text cannot:
each section's id, place, length and words, and the takes:

    {"sections": [{"id": "s1", "text": "Everything in ...", "start": 0.0, "length": 3.1,
                   "counts": "audio", "take": "t1",
                   "script": [{"text": "Everything", "start": 0.0, "length": 0.6}, ...],
                   "audio": [{"text": "Everything", "start": 0.05, "length": 0.48}, ...]}],
     "takes": [{"id": "t1", "file": "assets/audio/take-1.webm", "start": 0.0, "offset": 3.0,
                "sections": ["s1", "s2"]}]}

Times: a section's ``start`` counts from its clip's start; a word's
``start`` from its section's start.

Two word tracks per section:

* **script words**, planned from the text alone and moved by hand; while
  a section has no audio words, editing its text spreads them evenly;
* **audio words**, found in a recording on request, one per script word
  (the n-th audio word is the n-th script word; None where the recording
  has nothing for it).

``counts`` says which track counts for the section: what its coupled
events, retimed scenes and subtitles follow.

A *take* is one recording, kept whole: it plays from its ``start`` (on
the clip, at ``offset`` seconds into its file) under the sections it
holds, which move with it.

Design decisions:

* **The text is its own file**, plain lines, so it can be written in any
  editor; only places and times live in JSON.
* **Editing the text keeps places**: old and new lines are matched by
  their text (difflib); a matched or changed line keeps its section (id,
  place, take); a new line becomes a section right after the one before
  it in the text, overlapping rather than pushing others away.
* **Words have a start and a length**, the time the word is spoken; a
  word's end is not the next word's start.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .transcript import SUBTITLE_CHARACTERS, Subtitle, _split, tokens, word_key
from .transcript import Word as TimedWord

SCRIPTS_FOLDER = "scripts"
"""Where a project's scripts are, one per scene."""

GAP = 0.4
"""Seconds between a new section and the section before it."""
LETTERS_PER_SECOND = 14.0
"""How fast a script is planned to be read: a letter, or the space after a
word, takes 1/14 s (about 120 words a minute; reanimate's fakeTranscript)."""
SENTENCE_PAUSE = 0.3
"""Seconds of planned pause after a sentence."""
WORD_SHARE = 0.85
"""How much of its planned slot a word is spoken; the rest is the pause after it."""

SCRIPT, AUDIO = "script", "audio"
"""The two word tracks of a section."""


@dataclass(frozen=True, slots=True)
class Word:
    """A word of a section: as written, when it starts (seconds from the
    section's start) and how long it is spoken."""

    text: str
    start: float
    length: float

    @property
    def end(self) -> float:
        return self.start + self.length

    @property
    def key(self) -> str:
        """Its letters and digits in lower case (what automatic coupling matches)."""
        return word_key(self.text)


@dataclass(frozen=True)
class Section:
    """One line of a script on the timeline (see the module docs)."""

    id: str
    text: str
    start: float
    """Seconds from the start of the scene's clip."""
    length: float
    script_words: tuple[Word, ...]
    audio_words: tuple[Word | None, ...] | None = None
    """One per script word once found in a recording, else None."""
    counts: str = SCRIPT
    """Which track counts: SCRIPT or AUDIO."""
    take: str | None = None
    """The id of the take it was recorded in, if any."""

    @property
    def end(self) -> float:
        return self.start + self.length

    @property
    def words(self) -> tuple[Word, ...]:
        """The words of the track that counts (an audio word not found:
        its script word)."""
        if self.counts != AUDIO or self.audio_words is None:
            return self.script_words
        return tuple(heard if heard is not None else planned for planned, heard in zip(self.script_words, self.audio_words, strict=True))

    def track(self, which: str) -> tuple[Word | None, ...]:
        if which == SCRIPT:
            return self.script_words
        if which == AUDIO:
            if self.audio_words is None:
                raise ValueError(f"section {self.id} has no audio words yet")
            return self.audio_words
        raise ValueError(f"a section's tracks are {SCRIPT!r} and {AUDIO!r}, not {which!r}")


@dataclass(frozen=True)
class Take:
    """One recording, kept whole, under the sections recorded in it."""

    id: str
    file: str
    """Path inside the project."""
    start: float
    """Where it plays from, in seconds from the clip's start."""
    offset: float = 0.0
    """Where in the file it plays from (after the countdown)."""
    sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class Script:
    """The script of scene ``scene``: its sections in text order, and takes."""

    scene: str
    sections: tuple[Section, ...] = ()
    takes: tuple[Take, ...] = field(default=())

    # -- reading -------------------------------------------------------------

    @property
    def text(self) -> str:
        return "\n".join(section.text for section in self.sections)

    def section(self, id: str) -> Section:
        for section in self.sections:
            if section.id == id:
                return section
        raise KeyError(f"the script of {self.scene} has no section {id!r}")

    def take(self, id: str) -> Take:
        for take in self.takes:
            if take.id == id:
                return take
        raise KeyError(f"the script of {self.scene} has no take {id!r}")

    @property
    def length(self) -> float:
        """Until its last section ends (from the clip's start)."""
        return max((section.end for section in self.sections), default=0.0)

    def word_names(self) -> dict[str, tuple[str, int]]:
        """Each word's name for automatic coupling (its key, then ``key.2``,
        ``key.3`` for later ones), to (section id, word index)."""
        seen: dict[str, int] = {}
        names = {}
        for section in self.sections:
            for index, word in enumerate(section.script_words):
                count = seen[word.key] = seen.get(word.key, 0) + 1
                names[word.key if count == 1 else f"{word.key}.{count}"] = (section.id, index)
        return names

    def word_time(self, section: str, index: int) -> float:
        """When word ``index`` of ``section`` starts (on the track that
        counts), in seconds from the clip's start."""
        found = self.section(section)
        return found.start + found.words[index].start

    def subtitles(self, characters: int = SUBTITLE_CHARACTERS) -> list[Subtitle]:
        """The subtitles of the words that count, in seconds from the clip's start."""
        subtitles = []
        for section in self.sections:
            timed = [TimedWord(word.text, section.start + word.start, section.start + word.end) for word in section.words]
            if timed:
                subtitles += _split(timed, characters)
        return subtitles

    # -- editing (each returns a new Script) ---------------------------------

    @classmethod
    def new(cls, scene: str, text: str) -> Script:
        return cls(scene).edit(text)

    def edit(self, text: str) -> Script:
        """The script with text ``text`` (see the module docs: places kept)."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        old = list(self.sections)
        matcher = difflib.SequenceMatcher(None, [section.text for section in old], lines, autojunk=False)
        sections: list[Section] = []
        ids = _Ids("s", [section.id for section in old])
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                sections += old[i1:i2]
                continue
            kept = old[i1:i2]
            for offset, line in enumerate(lines[j1:j2]):
                if offset < len(kept):
                    sections.append(_retext(kept[offset], line))
                else:
                    after = sections[-1].end + GAP if sections else 0.0
                    length = planned_length(line)
                    sections.append(Section(ids.next(), line, round(after, 3), round(length, 3), spread(line, length)))
        present = {section.id for section in sections}
        takes = tuple(replace(take, sections=tuple(id for id in take.sections if id in present)) for take in self.takes)
        return replace(self, sections=tuple(sections), takes=tuple(take for take in takes if take.sections))

    def with_section(self, section: Section) -> Script:
        return replace(self, sections=tuple(section if old.id == section.id else old for old in self.sections))

    def move_section(self, id: str, start: float) -> Script:
        """Section ``id`` starting at ``start``; a section of a take moves
        its take, and every section of it, by as much."""
        section = self.section(id)
        if section.take is not None:
            return self.move_take(section.take, self.take(section.take).start + start - section.start)
        return self.with_section(replace(section, start=round(max(0.0, start), 3)))

    def move_take(self, id: str, start: float) -> Script:
        take = self.take(id)
        delta = max(start, -min((self.section(member).start for member in take.sections), default=0.0)) - take.start
        script = self
        for member in take.sections:
            moved = script.section(member)
            script = script.with_section(replace(moved, start=round(moved.start + delta, 3)))
        return replace(script, takes=tuple(replace(t, start=round(t.start + delta, 3)) if t.id == id else t for t in script.takes))

    def resize_section(self, id: str, length: float) -> Script:
        """Section ``id`` ``length`` seconds long (its words stay; never
        shorter than its last word's end)."""
        section = self.section(id)
        last = max((word.end for word in section.script_words + tuple(w for w in section.audio_words or () if w)), default=0.0)
        return self.with_section(replace(section, length=round(max(length, last, 0.05), 3)))

    def move_words(self, id: str, which: str, words: list[tuple[int, float, float]]) -> Script:
        """Words of section ``id``'s track ``which``: (index, start, length)
        each, in seconds from the section's start. Words keep their order;
        a word past the section's end makes the section longer."""
        section = self.section(id)
        track = list(section.track(which))
        for index, start, length in words:
            if not 0 <= index < len(track) or track[index] is None:
                raise ValueError(f"section {id} has no {which} word {index}")
            track[index] = Word(track[index].text, round(max(0.0, start), 3), round(max(0.02, length), 3))  # type: ignore[union-attr]
        placed = [(index, word) for index, word in enumerate(track) if word is not None]
        moved = {index for index, _, _ in words}
        for (i, earlier), (j, later) in zip(placed, placed[1:], strict=False):
            if (i in moved or j in moved) and later.start <= earlier.start:
                raise ValueError("words keep their order: a word cannot be moved past its neighbour")
        changed = replace(section, script_words=tuple(track)) if which == SCRIPT else replace(section, audio_words=tuple(track))
        end = max(word.end for _, word in placed) if placed else 0.0
        return self.with_section(replace(changed, length=round(max(changed.length, end), 3)))

    def choose(self, id: str, which: str) -> Script:
        """Which track counts for section ``id``."""
        section = self.section(id)
        section.track(which)  # checks it exists
        return self.with_section(replace(section, counts=which))

    def spread_words(self, id: str) -> Script:
        """Section ``id``'s script words read out evenly over its length."""
        section = self.section(id)
        return self.with_section(replace(section, script_words=spread(section.text, section.length)))

    def fit_length(self, id: str) -> Script:
        """Section ``id`` as long as its words (the track that counts) and a breath."""
        section = self.section(id)
        end = max((word.end for word in section.words), default=0.0)
        return self.with_section(replace(section, length=round(end + 0.2, 3)))

    def equal_gaps(self, ids: list[str], gap: float) -> Script:
        """Sections ``ids`` in their timeline order, ``gap`` seconds apart,
        the first staying where it is (takes move whole)."""
        chosen = sorted((self.section(id) for id in ids), key=lambda section: section.start)
        script = self
        for before, section in zip(chosen, chosen[1:], strict=False):
            script = script.move_section(section.id, script.section(before.id).end + gap)
        return script

    def add_take(self, file: str, offset: float, sections: list[str], heard: dict[str, list[Word | None]]) -> Script:
        """A take of ``file`` (from ``offset`` seconds in) recording
        ``sections``; ``heard``: per section, its audio words in seconds
        from the take's start. The sections are placed where the take
        says, from the first one's place; their tracks become audio."""
        if not sections:
            raise ValueError("a take records at least one section")
        order = [section.id for section in self.sections]
        sections = sorted(sections, key=order.index)
        ids = _Ids("t", [take.id for take in self.takes])
        start = self.section(sections[0]).start
        script = self
        take_id = ids.next()
        firsts = {}
        for id in sections:
            words = heard[id]
            found = [word.start for word in words if word is not None]
            firsts[id] = min(found) if found else None
        first_heard = firsts[sections[0]] or 0.0
        for id in sections:
            section = script.section(id)
            words = heard[id]
            begin = firsts[id] if firsts[id] is not None else first_heard
            relative = tuple(None if word is None else Word(word.text, round(word.start - begin, 3), round(word.length, 3)) for word in words)
            if len(relative) != len(section.script_words):
                raise ValueError(f"section {id} has {len(section.script_words)} words but the take gives {len(relative)}")
            last = max((word.end for word in relative if word is not None), default=0.0)
            script = script.with_section(
                replace(
                    section,
                    start=round(start + begin - first_heard, 3),
                    length=round(max(last + 0.2, 0.05), 3),
                    audio_words=relative,
                    counts=AUDIO,
                    take=take_id,
                )
            )
        old_takes = tuple(replace(take, sections=tuple(id for id in take.sections if id not in sections)) for take in script.takes)
        take = Take(take_id, file, round(start - first_heard, 3), round(offset, 3), tuple(sections))
        return replace(script, takes=tuple(t for t in old_takes if t.sections) + (take,))

    def remove_take(self, id: str) -> Script:
        """Take ``id`` gone; its sections keep their places and audio words, free to move."""
        take = self.take(id)
        script = self
        for member in take.sections:
            script = script.with_section(replace(script.section(member), take=None))
        return replace(script, takes=tuple(t for t in script.takes if t.id != id))

    # -- files ---------------------------------------------------------------

    def save(self, folder: Path) -> None:
        """Write ``<scene>.txt`` and ``<scene>.json`` into ``folder``."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{self.scene}.txt").write_text(self.text + "\n", encoding="utf-8")
        data = {
            "sections": [
                {
                    "id": section.id,
                    "text": section.text,
                    "start": section.start,
                    "length": section.length,
                    "counts": section.counts,
                    "take": section.take,
                    "script": [_word_json(word) for word in section.script_words],
                    "audio": None if section.audio_words is None else [None if word is None else _word_json(word) for word in section.audio_words],
                }
                for section in self.sections
            ],
            "takes": [{"id": take.id, "file": take.file, "start": take.start, "offset": take.offset, "sections": list(take.sections)} for take in self.takes],
        }
        (folder / f"{self.scene}.json").write_text(_dump(data), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, scene: str) -> Script:
        """Read ``<scene>.txt`` and its places from ``<scene>.json``, if
        any; a text changed outside the editor keeps places (:meth:`edit`)."""
        text = (folder / f"{scene}.txt").read_text(encoding="utf-8")
        timing = folder / f"{scene}.json"
        saved = cls(scene)
        if timing.exists():
            try:
                data = json.loads(timing.read_text(encoding="utf-8"))
                saved = cls(scene, tuple(_section(item) for item in data["sections"]), tuple(_take(item) for item in data.get("takes", [])))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{timing} is not a script's places: {error}") from None
        return saved.edit(text)


def hear(script: Script, sections: list[str], sound: Any, offset: float = 0.0, model: str | None = None, language: str | None = None) -> dict[str, list[Word | None]]:
    """Per section of ``sections`` (recorded in one go in ``sound``, from
    ``offset`` seconds in), its words as Whisper hears them, in seconds
    from ``offset`` (what :meth:`Script.add_take` takes). Raises when
    Whisper is missing or hears nothing."""
    from .alignment import DEFAULT_MODEL, time_take

    order = [section.id for section in script.sections]
    chosen = [script.section(id) for id in sorted(sections, key=order.index)]
    timed = list(time_take(sound, "\n".join(section.text for section in chosen), offset, model or DEFAULT_MODEL, language))
    heard: dict[str, list[Word | None]] = {}
    for section in chosen:
        count = len(section.script_words)
        words, timed = timed[:count], timed[count:]
        heard[section.id] = [Word(word.text, word.start, max(0.02, word.end - word.start)) for word in words]
    return heard


def planned_take(script: Script, sections: list[str]) -> dict[str, list[Word | None]]:
    """What :func:`hear` gives when nothing can be heard: the sections'
    script words, one section after another as they are placed now."""
    order = [section.id for section in script.sections]
    chosen = [script.section(id) for id in sorted(sections, key=order.index)]
    first = chosen[0].start
    return {section.id: [Word(word.text, section.start - first + word.start, word.length) for word in section.script_words] for section in chosen}


def script_scenes(folder: Path) -> list[str]:
    """The scenes that have a script in ``folder``."""
    return sorted(path.stem for path in folder.glob("*.txt")) if folder.is_dir() else []


def planned_length(text: str) -> float:
    """How long ``text`` takes read out at the planned pace."""
    found = tokens(text)
    letters = sum(len(token.key) + 1 for token in found)
    sentences = sum(1 for token in found if token.text.endswith((".", "!", "?")))
    return max(0.3, letters / LETTERS_PER_SECOND + SENTENCE_PAUSE * sentences)


def spread(text: str, length: float) -> tuple[Word, ...]:
    """``text``'s words read out evenly over ``length`` seconds: each gets
    a slot by its letters (and the space after it), and is spoken for
    WORD_SHARE of it."""
    found = tokens(text)
    weights = [len(token.key) + 1 for token in found]
    total = sum(weights) or 1
    words, time = [], 0.0
    for token, weight in zip(found, weights, strict=True):
        slot = length * weight / total
        words.append(Word(token.text, round(time, 3), round(max(0.02, slot * WORD_SHARE), 3)))
        time += slot
    return tuple(words)


def _retext(section: Section, text: str) -> Section:
    """``section`` with its line changed to ``text``: its place and take
    stay; its script words are spread anew over its length; its audio
    words are matched to the new words (alignment.align)."""
    if text == section.text:
        return section
    audio = section.audio_words
    if audio is not None:
        from .alignment import align

        heard = [TimedWord(word.text, word.start, word.end) for word in audio if word is not None]
        if heard:
            matched = align(text, heard).words
            audio = tuple(Word(word.text, round(word.start, 3), round(max(0.02, word.end - word.start), 3)) for word in matched)
        else:
            audio = tuple(None for _ in tokens(text))
    return replace(section, text=text, script_words=spread(text, section.length), audio_words=audio)


class _Ids:
    """New ids ``<prefix><n>`` after the ones in use."""

    def __init__(self, prefix: str, used: list[str]) -> None:
        self.prefix = prefix
        numbers = [int(match[1]) for id in used if (match := re.fullmatch(rf"{prefix}(\d+)", id))]
        self.count = max(numbers, default=0)

    def next(self) -> str:
        self.count += 1
        return f"{self.prefix}{self.count}"


def _word_json(word: Word) -> dict[str, Any]:
    return {"text": word.text, "start": word.start, "length": word.length}


def _word(data: Any) -> Word:
    return Word(str(data["text"]), float(data["start"]), float(data["length"]))


def _section(data: Any) -> Section:
    audio = data.get("audio")
    return Section(
        str(data["id"]),
        str(data["text"]),
        float(data["start"]),
        float(data["length"]),
        tuple(_word(word) for word in data["script"]),
        None if audio is None else tuple(None if word is None else _word(word) for word in audio),
        str(data.get("counts", SCRIPT)),
        data.get("take"),
    )


def _take(data: Any) -> Take:
    return Take(str(data["id"]), str(data["file"]), float(data["start"]), float(data.get("offset", 0.0)), tuple(str(id) for id in data.get("sections", [])))


def _dump(data: dict[str, Any]) -> str:
    """JSON with one word per line, so a diff shows which word moved."""
    lines = ["{", '  "sections": [']
    sections = []
    for section in data["sections"]:
        head = {key: section[key] for key in ("id", "text", "start", "length", "counts", "take")}
        body = [f"    {{{json.dumps(head, ensure_ascii=False)[1:-1]},"]
        for track in ("script", "audio"):
            words = section[track]
            if words is None:
                body.append(f'      "{track}": null' + ("," if track == "script" else ""))
                continue
            items = ",\n".join(f"        {json.dumps(word, ensure_ascii=False)}" for word in words)
            body.append(f'      "{track}": [\n{items}\n      ]' + ("," if track == "script" else ""))
        body.append("    }")
        sections.append("\n".join(body))
    lines.append(",\n".join(sections))
    lines.append("  ],")
    lines.append(f'  "takes": {json.dumps(data["takes"], ensure_ascii=False)}')
    lines.append("}")
    return "\n".join(lines) + "\n"
