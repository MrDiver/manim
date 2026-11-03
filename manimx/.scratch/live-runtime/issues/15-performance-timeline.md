# 15: Performance.timeline()

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A recorded `Performance` becomes an ordinary `Timeline`.

- Each visit is one `Clip`. It reuses the recorded Logs, without replaying, and carries over the visit's emits, cues and sounds.
- From that Timeline you get video with the raw audio, stems, the Kdenlive export and a transcript through `voice.transcribe`.

**Blocked by:** 07 Performance recording

**Status:** resolved

- [x] A recorded talk renders to video with its audio in sync
- [x] The Kdenlive export and the transcript work
- [x] Emits, cues and sounds that started before a visit are carried over

## Answer

`Performance.timeline(presentation=None)`, built in `manimx/animation/visits.py`: one Clip per visit, named `<Slide>#<visit>`. Its pieces (played parts and scaled holds) are chained through `<clip>:piece:<n>` emits. It shares the recording runners' Logs (`Performance.logs`, not saved); a loaded Performance replays each slide once. Emits are scoped `<clip>:<event>`, cues keep their names, a sound playing at a visit's start carries on, and every sound stops at its visit's end. The raw audio is an AudioClip at `audio.start`. `Performance.transcript()` runs `voice.transcribe` shifted to the presentation clock. Tests: `tests/test_performance_timeline.py` (transcription mocked at `voice.alignment.recognize`).
