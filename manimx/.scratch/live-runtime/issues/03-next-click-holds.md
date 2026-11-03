# 03: next_click(offline=…) holds

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `self.next_click(offline=1.0)` inside a scene. Run live, the scene holds until a click arrives. Rendered offline, the click becomes a wait of `offline` seconds, and `0` skips it. The click stays an editable hold in the NLE.

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** ready-for-agent

- [ ] A runner test: the scene holds until a `next` input, then continues at that tick
- [ ] Offline rendering waits `offline` seconds; `offline=0` skips the click
- [ ] Retiming in the NLE treats a click like any other hold
