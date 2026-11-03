# 16: Audio-mark retiming

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** In a Performance timeline, clicks are **audio marks**: events at seconds of the recording.

- A visit clip contains only played pieces.
- `set_speed` and `set_scale` scale only played pieces, and the holds absorb the difference.
- Moving or trimming the audio moves the marks.
- A mark inside audio that was cut away snaps to the join.
- `Clip.move` shifts a visit by an offset from its mark.

This needs these timing changes:
- `Clip.start_event` plus an offset
- `AudioClip` marks merged into the word events
- zero-length live segments become pieces of their own

**Blocked by:** 15 Performance.timeline()

**Status:** resolved

- [x] Tests cover speed, scale, move and cut (port `live/audio_sync` from the prototypes)
- [x] The picture never runs ahead of the voice

## Answer

`Clip.start_event` + `Clip.offset` (placed in `Timeline._place`; `move`
keeps the distance), `AudioClip.marks` (events at seconds of the sound,
snapped to the join when cut away in `Timeline.word_events`). `visits.py`
now makes only played pieces (zero-length segments are pieces); a piece
after a hold waits for `<clip>:mark:<n>`, the exit for `<clip>:mark:out`;
HOLD pieces and their scales are gone. `SceneRunner.segment_starts`
replaces `_starts()`. Tests: six new ones in `tests/test_performance_timeline.py`.
Note: `Clip.start` of an anchored clip is placed on resolve; reading it
resolves the timeline first, so it is never stale
(`test_start_of_a_clip_anchored_to_an_event_is_current_without_resolve`).
