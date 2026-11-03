# 09: Rust append paths

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A fragment no longer forces a full plan rebuild, which takes 0.6 s for 10k nodes. The Rust `Evaluator` gains `add_signals`, `add_entries` and `replace_track`, with a per-track stale mark, and `set` keeps a dirty-slot list.

**Blocked by:** 08 Handlers and fragments

**Status:** ready-for-agent

- [ ] Appending gives the same samples as a full rebuild (tested through the Python bindings)
- [ ] A benchmark shows the fragment cost is no longer proportional to the size of the scene
- [ ] No old copies of tracks stay in memory
