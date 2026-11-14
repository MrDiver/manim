"""Voice: transcripts, alignment, subtitles, and scenes retimed to the
words of their scripts (manimx/voice/, timing.py, project.py; ADR-0004).
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from manimx.animation import Scene, Sound
from manimx.playback import Timeline
from manimx.drivers import FrameSource, ImageSequence, RenderSettings, VideoFile, render
from manimx.examples.navigation import config
from manimx.project import ClipEntry, Project
from manimx.voice import Script, Subtitle, Transcript, Word, align, srt, trim_silence
from manimx.voice import script as scripts
from manimx.voice.transcript import tokens

TEXT = "Every circle, every square.\nTime has run out for the square\nand now the circle."


def timed(text: str, start: float = 1.0, step: float = 0.5) -> Transcript:
    """``text`` with a word every ``step`` seconds from ``start``, each 0.4 s long."""
    return Transcript(text, tuple(Word(token.text, start + index * step, start + index * step + 0.4) for index, token in enumerate(tokens(text))))


def script(text: str = TEXT) -> Script:
    """The script of ``Synced``: a section per line, its words every 0.5 s from 1 s (as :func:`timed`)."""
    planned = Script.new("Synced", text)
    words = iter(timed(text).words)
    for section in planned.sections:
        mine = [next(words) for _ in section.script_words]
        placed = tuple(scripts.Word(word.text, round(word.start - mine[0].start, 3), 0.4) for word in mine)
        planned = planned.with_section(scripts.replace(section, start=mine[0].start, length=round(mine[-1].end - mine[0].start, 3), script_words=placed))
    return planned


def test_words_have_keys_sections_and_lines() -> None:
    words = tokens("Let's go!\n[part-2]\nVoice. — 3")
    assert [(word.text, word.key, word.section, word.line) for word in words] == [
        ("Let's", "lets", None, 0),
        ("go!", "go", None, 0),
        ("Voice.", "voice", "part-2", 2),
        ("3", "3", "part-2", 2),
    ]  # a dash is no word, a marker is no word






def test_subtitles_are_lines_split_at_pauses() -> None:
    transcript = timed(TEXT)
    assert transcript.subtitles() == [
        Subtitle(1.0, 2.9, "Every circle, every square."),
        Subtitle(3.0, 6.4, "Time has run out for the square"),
        Subtitle(6.5, 8.4, "and now the circle."),
    ]
    long = Transcript("one two three four", (Word("one", 0, 0.4), Word("two", 0.5, 0.9), Word("three", 2.0, 2.4), Word("four", 2.5, 2.9)))
    assert [item.text for item in long.subtitles(characters=10)] == ["one two", "three four"]  # at the long pause
    assert srt(long.subtitles(characters=10)[:1]) == "1\n00:00:00,000 --> 00:00:00,900\none two\n\n"


def test_the_text_takes_the_times_of_the_words_it_matches() -> None:
    heard = [Word("If", 1.0, 1.2), Word("you", 1.2, 1.4), Word("flash", 1.5, 2.0), Word("3", 3.0, 3.5), Word("dots", 4.0, 4.5), Word("um", 5.0, 5.2)]
    transcript = align("Every flash, three new dots", heard)
    starts = [(word.text, round(word.start, 3), round(word.end, 3)) for word in transcript.words]
    assert starts == [
        ("Every", 1.0, 1.4),  # replaces "If you": their span
        ("flash,", 1.5, 2.0),  # matches
        ("three", 3.0, 3.312),  # "three new" replaces "3": its span, by letters
        ("new", 3.312, 3.5),
        ("dots", 4.0, 4.5),
    ]  # "um" is not in the text: left out




def test_word_spans_lose_the_silence_around_them() -> None:
    rate = 16_000
    samples = np.zeros(3 * rate, dtype=np.float32)
    samples[rate : 2 * rate] = 0.5 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)  # a word from 1 s to 2 s
    samples += np.random.default_rng(1).normal(0, 1e-3, samples.shape).astype(np.float32)  # room noise
    [word] = trim_silence([Word("word", 0.5, 2.8)], Sound(samples, rate))
    assert word.start == pytest.approx(1.0, abs=0.04) and word.end == pytest.approx(2.0, abs=0.04)


class Synced(Scene):
    """Moves on 1 s of scene time; its retime at 0.5 s is on the event "square"."""

    def construct(self) -> None:
        self.wait(0.5)
        self.retime("square")
        self.wait(0.5)


def test_a_clip_retimes_to_the_words_of_its_own_script() -> None:
    timeline = Timeline()
    clip = timeline.add(Synced().prepare(), start=2.0)
    other = timeline.add(Synced().prepare(), start=2.0)
    clip.set_script(script())
    # "square" is the 4th word: 1 s + 3 * 0.5 s into the clip, coupled by its name
    assert clip.own_events()["square"] == pytest.approx(2.5) and "square.2" in clip.own_events()
    assert clip.compiled_time(4.5) == pytest.approx(0.5)
    # another clip's events are its own: the other clip has no script, its retime is free (its own pace)
    assert "square" not in timeline.event_times() and other.compiled_time(2.5) == pytest.approx(0.5)
    clip.move(3.0)
    assert clip.compiled_time(5.5) == pytest.approx(0.5)  # the script moves with its clip
    clip.set_events({}, {"square": ("s2", 6)})  # coupled by hand to the second "square"
    second = clip.script.word_time("s2", 6)
    assert clip.compiled_time(3.0 + second) == pytest.approx(0.5)
    clip.set_events({"square": 1.25}, {})  # fixed: no script needed
    assert clip.compiled_time(4.25) == pytest.approx(0.5)
    clip.set_events({}, {}, by_name=False)
    assert "square" not in clip.own_events()
    assert timeline.subtitles()[0] == Subtitle(4.0, 5.9, "Every circle, every square.")


def test_a_take_plays_under_its_sections_and_moves_with_them() -> None:
    planned = script()
    heard = {section.id: [scripts.Word(word.text, 2.0 + word.start, 0.3) for word in section.script_words] for section in planned.sections[:1]}
    taken = planned.add_take("assets/voice.wav", 0.5, ["s1"], heard)
    timeline = Timeline()
    clip = timeline.add(Synced().prepare(), start=1.0)
    sound = Sound(np.ones(4 * 8000, dtype=np.float32) * 0.5, 8000)
    clip.set_script(taken, {"t1": sound})
    [(at, skip, played, volume)] = clip.placed_sounds()
    assert played is sound and skip == 0.5 and at == pytest.approx(1.0 + taken.takes[0].start)
    assert timeline.audio(0.0, timeline.duration + 4, 8000).any()


def test_projects_read_scripts_and_clip_events(tmp_path) -> None:
    root = tmp_path / "project"
    (root / "scenes").mkdir(parents=True)
    (root / "scenes" / "__init__.py").write_text("")  # a package, like every project's (not a namespace one)
    (root / "scenes" / "synced.py").write_text(
        "from manimx import Scene\n\n\nclass Synced(Scene):\n    def construct(self):\n        self.wait(0.5)\n        self.retime('square')\n        self.wait(0.5)\n"
    )
    script().save(root / "scripts")
    data = {
        "format": 3,
        "name": "voiced",
        "scenes": {"Synced": {"module": "scenes.synced"}},
        "timeline": {"clips": [{"scene": "Synced", "start": 1.0, "events": {"square": {"word": ["s2", 6]}}}]},
    }
    (root / "manimx.json").write_text(json.dumps(data))
    project = Project.load(root)
    assert project.timeline[0].events == {"square": ("s2", 6)} and project.timeline[0].couple
    timeline = project.build_timeline()
    clip = timeline.clips[0]
    assert clip.compiled_time(1.0 + clip.script.word_time("s2", 6)) == pytest.approx(0.5)
    assert project.to_json()["timeline"]["clips"][0]["events"] == {"square": {"word": ["s2", 6]}}
    assert project.script_scenes() == ["Synced"]
    project.delete_script("Synced")
    assert project.script("Synced") is None and project.build_timeline().clips[0].script is None
    data["timeline"]["clips"][0]["events"] = {"square": 3}
    (root / "manimx.json").write_text(json.dumps(data))
    with pytest.raises(Exception, match="a clip event is"):
        Project.load(root)
    assert ClipEntry("Synced").events == {}








def test_videos_carry_the_subtitles_and_an_srt_file(tmp_path) -> None:
    lines = [Subtitle(0.2, 0.6, "first"), Subtitle(0.9, 2.0, "second")]
    source = FrameSource(Synced().prepare().frame_at, 1.0, subtitles=lambda: lines)
    settings = RenderSettings(config(64, 36), fps=10, start=0.5, end=1.0)
    render(source, VideoFile(tmp_path / "video.mp4"), settings)
    render(source, ImageSequence(tmp_path / "frames"), settings)
    shifted = "1\n00:00:00,000 --> 00:00:00,100\nfirst\n\n2\n00:00:00,400 --> 00:00:00,600\nsecond\n\n"
    assert (tmp_path / "video.srt").read_text() == shifted  # only the rendered range, from its start
    assert (tmp_path / "frames" / "subtitles.srt").read_text() == shifted
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(tmp_path / "video.mp4")],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert result.stdout.split() == ["video", "subtitle"]




def test_the_example_voice_scene_follows_its_recording() -> None:
    root = Path(__file__).parent / "projects" / "example-project"
    spec = importlib.util.spec_from_file_location("example_voice", root / "scenes" / "voice.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    voice = Script.load(root / "scripts", "Voice")
    assert voice.sections[0].text == "Everything in this animation is timed by my voice." and voice.takes[0].file == "assets/audio/voice.m4a"
    prepared = module.Voice().prepare()
    words = [word for section in voice.sections for word in section.words]
    assert len(prepared.segments[0].retimes) == len(words) == 46
    # Spoken 10 % slower: every section later and longer; every word still lands on its retime.
    slower = voice
    for section in voice.sections:
        stretched = tuple(scripts.Word(word.text, 1.1 * word.start, 1.1 * word.length) for word in section.audio_words)
        slower = slower.with_section(scripts.replace(section, start=1.1 * section.start, audio_words=stretched))
    timeline = Timeline()
    clip = timeline.add(prepared, start=1.0)
    clip.set_script(slower)
    for section, index in (("s2", 3), ("s6", 2)):
        planned, spoken = voice.word_time(section, index), slower.word_time(section, index)
        assert clip.compiled_time(1.0 + spoken) == pytest.approx(planned, abs=1e-6)


def test_transcribe_writes_down_what_whisper_hears(monkeypatch) -> None:
    from manimx.voice import alignment

    rate = 8000
    samples = np.zeros(3 * rate, dtype=np.float32)
    samples[rate // 2 : rate] = 0.5  # "Hello." from 0.5 s, then "Bye" from 1.5 s
    samples[3 * rate // 2 : 2 * rate] = 0.5
    samples[rate // 4 :] += np.random.default_rng(2).normal(0, 1e-3, 11 * rate // 4).astype(np.float32)  # room noise after digital silence
    heard = [Word("Hello.", 0.3, 1.4), Word("Bye", 1.5, 2.5)]
    monkeypatch.setattr(alignment, "recognize", lambda sound, model, language: heard)
    transcript = alignment.transcribe(Sound(samples, rate))
    assert transcript.text == "Hello.\nBye"  # a line per sentence
    spans = [(word.start, word.end) for word in transcript.words]
    assert np.allclose(spans, [(0.5, 1.0), (1.5, 2.0)], atol=0.03)  # the loud parts (50 ms smoothing)
    assert alignment.transcribe(Sound(samples, rate), "Hello. Goodbye").words[1].start == pytest.approx(1.5)
    assert alignment._mono(Sound(np.ones((48_000, 2), dtype=np.float32), 48_000), 16_000).shape == (16_000,)


def test_transcribing_needs_faster_whisper(monkeypatch) -> None:
    import builtins

    from manimx.voice import recognize

    real = builtins.__import__

    def without_whisper(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_whisper)
    with pytest.raises(RuntimeError, match="uv add 'manimx\\[voice\\]'"):
        recognize(Sound(np.zeros(800, dtype=np.float32), 8000))


def test_a_fake_transcript_reads_the_text_evenly() -> None:
    fake = Transcript.fake("Go now. Stop\nthere", start=1.0, letters_per_second=10.0)
    spans = [(word.text, round(word.start, 3), round(word.end, 3)) for word in fake.words]
    assert spans == [
        ("Go", 1.0, 1.2),
        ("now.", 1.3, 1.6),  # a sentence ends: a pause after it
        ("Stop", 2.0, 2.4),  # the line ends: a longer pause after it
        ("there", 3.0, 3.5),
    ]


def test_a_take_is_timed_from_where_its_part_starts(monkeypatch) -> None:
    from manimx.voice import alignment, time_take

    heard = [Word("three", 0.5, 0.8), Word("two", 1.5, 1.8), Word("Hello", 3.2, 3.6), Word("there", 3.7, 4.1)]
    monkeypatch.setattr(alignment, "recognize", lambda sound, model, language: heard)
    monkeypatch.setattr(alignment, "trim_silence", lambda words, sound: list(words))
    words = time_take(Sound(np.zeros(8000 * 5, dtype=np.float32), 8000), "Hello there!", offset=3.0)
    assert [(word.text, round(word.start, 3), round(word.end, 3)) for word in words] == [("Hello", 0.2, 0.6), ("there!", 0.7, 1.1)]

    monkeypatch.setattr(alignment, "recognize", lambda sound, model, language: [])
    with pytest.raises(ValueError, match="heard no words"):
        time_take(Sound(np.zeros(800, dtype=np.float32), 8000), "Hello", offset=0.0)
