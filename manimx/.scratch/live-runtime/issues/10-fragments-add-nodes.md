# 10: Fragments that add nodes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A handler can create and add new nodes. `SceneGraph.add_nodes`, `add_roots` and `add_child` and `ScenePlan.append` grow the plan without rebuilding it.

**Blocked by:** 09 Rust append paths

**Status:** resolved

- [x] A handler adds a node at "now", and it renders from then on
- [x] The result equals a full rebuild
- [x] Replaying the inputs gives the same node uids

## Answer

`add_nodes` (ticket 09) already takes new roots, so there is no separate
`add_roots`. New: `SceneGraph.add_child(parent, child, position)`; a
group that only took in nodes keeps the graph (its new nodes go in with
`add_nodes(nodes, [])`, then `add_child`; the group and what is above it
are built again on the next snapshot). A clipping group, or a group that
let a node go, still makes the graph again.

Node uids come from one process-wide counter: a replay in the same
process gives the same uids counted from the scene's first node (tested),
not the same absolute numbers.

bench_append.py, one join fragment: 10k nodes 60 ms (graph remake was
193 ms); 1k: 4.7 ms (15 ms). What remains is linear in the group's size
(its child list compared and built again).
