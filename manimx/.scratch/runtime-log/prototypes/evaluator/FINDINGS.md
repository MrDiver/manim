# Evaluator: can the native core take an appending scene?

Saved from agent D's report. The agent itself could not write the file. The benchmark is `bench_plan.py` in this folder.

## Answer

Not without a rebuild today, but the changes needed are small.

## Numbers

Root venv; scenes of Squares with a shift, 23 slots each.

| N squares | ScenePlan build | state_at, still |
|---|---|---|
| 10 | 1 ms | 0.001 ms |
| 1,000 | 50 ms | 0.004 ms |
| 10,000 | 605–634 ms | 0.04 ms |

`state_at` while things move takes 0.04–10 ms and depends on how much is moving, not on scene size. Evaluation is cheap; rebuilding the plan per fragment is the cost.

## Blockers

- `Evaluator::new` fixes the slot table.
- `add_track` sets `last_time = None`, so the next evaluation folds every track.
- `SceneGraph` is a frozen pyclass that is built whole.

## Already ready for appends

- Python: `_add_signal`, `add_derived`/`add_callback`
- Rust: `Resolver::sync` already emits `Change::Append` when new roots are added last.

## Proposal (new names)

- `Evaluator.add_signals(kinds, values) -> first_slot` and `Evaluator.add_entries(slot, base, entries)`. Each track keeps a `stale` mark instead of forcing a full fold.
- `SceneGraph.add_nodes`, `add_roots` and `add_child`.
- `ScenePlan.append(fragment)`.
- Fragment entries go last on each track. Being last means they win over later static placements on the same signal.
- New world changes: `Change::Remove{places}` and `Change::Move{from, to}`.
- Removed nodes stay in the tables, hidden through their present/parent slot. A deferred `compact()` cleans them up later.
