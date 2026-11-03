# 23: World Remove/Move changes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** The world contract gains `Change::Remove{places}` and `Change::Move{from, to}`. Removing or regrouping a node no longer forces a renderer `Reset`. Removed nodes are hidden, and a deferred `compact()` cleans them up.

**Blocked by:** 10 Fragments that add nodes

**Status:** resolved

- [x] A regroup or a removal during a live run produces no Reset
- [x] The frames equal a full rebuild
- [x] The design of the non-owning selection is decided and recorded

## Answer

`Change::Remove{places}` added; no `Move`. Places are slots in
painter's order: a removed leaf's place stays, empty, so nothing else
moves. A regroup re-resolves the smallest subtree whose places fit its
new leaves (the groups around the moved node, at worst the root) and
`Set`s them there in painter's order, emptying the rest: a moved leaf is
a `Set` of another place, which every backend already handles, so a
`Move{from,to}` would add a variant without saving work. Children
paired by uid in order; new ones after the last paired one append at the
root. Reset remains for clip scopes, masks, light count changes, and
(deferred `compact`) when empty places or dead mirror entries outnumber
live ones (>= 1024). The core's store renumbers painter's orders over
non-empty places (the vector depth bias grows with the order, so gaps
changed 4 pixels in test_rendering's jumping sequence).

Also fixed: a node moving between groups for the first time in a
fragment got a `parent` signal its graph node never learned, so it was
drawn in both groups (`SceneGraph.set_parent`). A group that "lets a
node go" never shrinks `render_children` (the old group keeps drawing
it by its `parent` slot), so that `_make_graph` path is not reached by
regroups.

Non-owning selection: not in the world contract. The world is flat (no
groups), so a selection has nothing to be there; in the scene graph a
second, non-owning parent would give a node two transforms. A selection
is a scene-side list of nodes acted on member by member; `Group` stays
the only owner (`parent_uid`). Nothing is built on it, so no ADR.

bench_remove.py (remove the middle square, frame render, best of 5):
1k squares 4.9 ms in place vs 10.8 ms for the scene sent whole to a new
renderer; 10k: 21 ms vs 62 ms.
