# 10: Fragments that add nodes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A handler can create and add new nodes. `SceneGraph.add_nodes`, `add_roots` and `add_child` and `ScenePlan.append` grow the plan without rebuilding it.

**Blocked by:** 09 Rust append paths

**Status:** ready-for-agent

- [ ] A handler adds a node at "now", and it renders from then on
- [ ] The result equals a full rebuild
- [ ] Replaying the inputs gives the same node uids
