# 14: InputTakes

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** You can save a run's inputs as an `InputTake(name, inputs, end, tick_rate)` in `takes/<Scene>.json`. You choose one take per scene, like a voice take, and offline rendering replays it. Keyframes are not takes.

**Blocked by:** 12 play_live games

**Status:** ready-for-agent

- [ ] Recording, saving, choosing and rendering a take gives the performed game
- [ ] A take that no longer fits the edited code is reported, not replayed silently
- [ ] Port the takes prototype tests
