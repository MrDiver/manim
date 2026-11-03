# 08: Handlers and fragments

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md) (ADR-0002)

**What to build:** `self.on(input, fn)`. When the input arrives, the runner runs `fn`. It uses the normal authoring API with a cursor at "now", and what it plays is appended to the growing `PreparedScene` as a fragment.

- A fragment placed during a hold extends that hold.
- Later static animations on the same signal start from wherever the fragment left the value.
- Each fragment reserves a range of placement orders.

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** ready-for-agent

- [ ] Determinism: the same (tick, name, value) inputs give equal prepared scenes
- [ ] Scrubbing behind "now" stays pure data, and NLE retiming still works after fragments
- [ ] Port the fragments prototype tests
