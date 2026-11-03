# 23: World Remove/Move changes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** The world contract gains `Change::Remove{places}` and `Change::Move{from, to}`. Removing or regrouping a node no longer forces a renderer `Reset`. Removed nodes are hidden, and a deferred `compact()` cleans them up.

**Blocked by:** 10 Fragments that add nodes

**Status:** ready-for-agent

- [ ] A regroup or a removal during a live run produces no Reset
- [ ] The frames equal a full rebuild
- [ ] The design of the non-owning selection is decided and recorded
