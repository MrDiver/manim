# 15: Performance.timeline()

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A recorded `Performance` becomes an ordinary `Timeline`.

- Each visit is one `Clip`. It reuses the recorded Logs, without replaying, and carries over the visit's emits, cues and sounds.
- From that Timeline you get video with the raw audio, stems, the Kdenlive export and a transcript through `voice.transcribe`.

**Blocked by:** 07 Performance recording

**Status:** ready-for-agent

- [ ] A recorded talk renders to video with its audio in sync
- [ ] The Kdenlive export and the transcript work
- [ ] Emits, cues and sounds that started before a visit are carried over
