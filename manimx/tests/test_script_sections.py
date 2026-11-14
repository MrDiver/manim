"""Scripts that belong to scenes (ADR-0004): sections, two word tracks, takes."""

from __future__ import annotations

import pytest

from manimx.voice.script import AUDIO, GAP, SCRIPT, Script, Word

TEXT = "Everything here is timed by my voice.\nEvery circle, every square."


def test_each_line_is_a_section_placed_after_the_one_before() -> None:
    script = Script.new("Intro", TEXT)
    first, second = script.sections
    assert (first.id, second.id) == ("s1", "s2")
    assert first.start == 0.0 and second.start == pytest.approx(first.end + GAP)
    assert [word.text for word in second.script_words] == ["Every", "circle,", "every", "square."]
    # words are spoken for part of their slot: a word's end is not the next one's start
    assert all(word.end < later.start for word, later in zip(first.script_words, first.script_words[1:]))
    assert script.text == TEXT


def test_editing_the_text_keeps_places_and_puts_a_new_line_after_its_predecessor() -> None:
    script = Script.new("Intro", TEXT).move_section("s2", 10.0)
    edited = script.edit("Everything here is timed by my voice.\nA new line.\nEvery circle, every square.")
    ids = [section.id for section in edited.sections]
    assert ids == ["s1", "s3", "s2"]
    assert edited.section("s2").start == 10.0  # kept its place
    assert edited.section("s3").start == pytest.approx(edited.section("s1").end + GAP)  # not at the start
    changed = edited.edit("Everything here is timed by my own voice.\nA new line.\nEvery circle, every square.")
    assert changed.section("s1").start == 0.0 and len(changed.section("s1").script_words) == 8


def test_words_move_inside_their_section_and_grow_it() -> None:
    script = Script.new("Intro", TEXT)
    section = script.section("s2")
    last = len(section.script_words) - 1
    moved = script.move_words("s2", SCRIPT, [(last, section.length + 1.0, 0.4)])
    assert moved.section("s2").length >= section.length + 1.4
    with pytest.raises(ValueError, match="order"):
        script.move_words("s2", SCRIPT, [(1, 0.0, 0.2)])


def test_a_take_is_kept_whole_and_its_sections_move_with_it() -> None:
    script = Script.new("Intro", TEXT)
    heard = {
        id: [Word(word.text, 1.0 + 0.5 * index + (5.0 if id == "s2" else 0.0), 0.3) for index, word in enumerate(script.section(id).script_words)]
        for id in ("s1", "s2")
    }
    taken = script.add_take("assets/audio/take.webm", 2.0, ["s1", "s2"], heard)
    take = taken.takes[0]
    assert take.sections == ("s1", "s2") and taken.section("s1").counts == AUDIO
    assert taken.section("s2").start - taken.section("s1").start == pytest.approx(5.0)
    moved = taken.move_section("s2", taken.section("s2").start + 3.0)
    assert moved.section("s1").start == pytest.approx(taken.section("s1").start + 3.0)  # the take moved whole
    assert moved.takes[0].start == pytest.approx(take.start + 3.0)
    # the script track can be chosen back, to compare
    assert taken.choose("s1", SCRIPT).section("s1").words == script.section("s1").script_words


def test_coupling_names_and_subtitles_follow_the_track_that_counts(tmp_path) -> None:
    script = Script.new("Intro", "Every circle, every square.")
    assert script.word_names()["every.2"] == ("s1", 2)
    assert script.word_time("s1", 2) == pytest.approx(script.section("s1").script_words[2].start)
    assert script.subtitles()[0].text == "Every circle, every square."
    script.save(tmp_path)
    again = Script.load(tmp_path, "Intro")
    assert again == script
    (tmp_path / "Intro.txt").write_text("Every circle, every square.\nAnd a triangle.\n")
    assert [section.id for section in Script.load(tmp_path, "Intro").sections] == ["s1", "s2"]
