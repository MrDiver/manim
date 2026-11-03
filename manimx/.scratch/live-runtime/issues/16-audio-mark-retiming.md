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

**Status:** ready-for-agent

- [ ] Tests cover speed, scale, move and cut (port `live/audio_sync` from the prototypes)
- [ ] The picture never runs ahead of the voice
