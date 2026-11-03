# 09: Rust append paths

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A fragment no longer forces a full plan rebuild, which takes 0.6 s for 10k nodes. The Rust `Evaluator` gains `add_signals`, `add_entries` and `replace_track`, with a per-track stale mark, and `set` keeps a dirty-slot list.

**Blocked by:** 08 Handlers and fragments

**Status:** resolved

- [x] Appending gives the same samples as a full rebuild (tested through the Python bindings)
- [x] A benchmark shows the fragment cost is no longer proportional to the size of the scene
- [x] No old copies of tracks stay in memory

## Answer

`Evaluator` gained `add_signals`, `add_entries`, `replace_track` (the old
entries are dropped) and `set_callback_start_values`, with a per-track
stale mark instead of `last_time = None`. The dirty-slot list `set` keeps
already existed (`changed`); new slots join it. `SceneGraph.add_nodes`
appends new roots; a group that took in a node makes the graph again.
`PreparedScene.append` refreshes only the start values of the touched
tracks, then calls `ScenePlan.append`; the runner calls it instead of
`refresh()`. Test: `test_appended_plan_gives_the_samples_of_a_full_rebuild`.
Benchmark `bench_append.py` (one fragment, 10k squares): 5 ms against a
950 ms rebuild; what is left that grows with the scene is the order
renumbering of ticket 08 and the root list of the snapshot.
