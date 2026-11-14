# 4. Scripts belong to scenes

Date: 2026-11-14
Status: accepted

## Context

A voice-over was a project-wide script (`scripts/narration.txt`) cut into
*parts* by `---` lines, each part one audio clip on its own track, its
words project-wide events. Any scene could `cue` or `wait_for` any word.
In use this was cumbersome:

- moving or editing words of one script retimed scenes everywhere, and
  every step of a drag was an edit;
- editing the text put every new word at the start of its part;
- word blocks were drawn up to the next word, so they had no relation to
  the spoken time;
- a recording was the only way to get usable word times, and recording
  and planning were one thing;
- `cue` (the clip is retimed) and `wait_for` (the scene holds) looked the
  same on the timeline, so it was not clear which one happened.

## Decision

**A script belongs to one scene** (`scripts/<Scene>.txt`, at most one per
scene). Changing a script changes that scene's clips only.

**One line of the file is a segment; on the timeline it is a section**: a
group placed by its start, relative to the scene's clip (moving the clip
moves its script). A section can be moved anywhere and resized; resizing
changes its length, never its words. Sections have stable ids (in
`scripts/<Scene>.json`); editing the text matches old and new lines by
their text, so a changed line keeps its place, and a new line goes right
after the section before it in the text, overlapping rather than pushing
others.

**Words have a start and a length**: a block exactly as long as the word
is spoken, which can be dragged and resized. Subtitles use these times.

**Two word tracks per section**:

- *script words*: planned, from the text alone, freely movable; while a
  section has no audio words, editing its text spreads its words evenly;
- *audio words*: found in a recording on request (right click: "find the
  word times"), matched to the script words, so the n-th audio word is
  the n-th script word.

Each section chooses which track counts (script until audio words exist,
then audio; switchable to compare). Events coupled to a word are coupled
to the *script word*; they take their time from whichever track counts.

**Takes stay whole.** A recording of several sections is one audio clip
under them; those sections move with it. Recording one section (right
click: "record") makes its own clip.

**Scene events are the scene's**, shown on its clip, not as words. Each is
either fixed (a time on the clip) or coupled to a word of the scene's
script, by hand or automatically (a setting of the clip: couple events to
script words of the same name). Retiming works without any script.

**Retime and hold are two things, in code and on screen**:

- `retime("x")` (was `cue`): the scene is at this point when x happens; the
  clip's time map speeds up or slows down to get there. Shown as a diamond,
  with the stretches played faster or slower tinted.
- `wait_for("x")`: the scene holds until x, then plays on. Shown as a
  hatched hold bar up to the event.

**Edits happen on release**: dragging moves only what is drawn; the edit is
sent once when the pointer is let go. Sliders stay live.

**A right-click menu** offers what can be done to the thing clicked
(recording, section, word, scene clip, event): finding word times,
subtitles, recording a section, coupling and uncoupling, snapping, playing
or looping a section, equal gaps, the deviation between script and audio
words.

No migration: projects are made anew in this format.

## Consequences

- `voice/script.py` and the editor's script tracks are rewritten; the
  `---` part and the `[name]` section header are gone, as are project-wide
  word events.
- Scenes use `retime` instead of `cue`.
- A word move recomputes one scene's clips; nothing else is retimed.
