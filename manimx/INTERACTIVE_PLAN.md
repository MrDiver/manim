# Interactive scenes: plan

Status: planned (2026-10-17), not built. Decisions so far: a native
window in the Rust core; click events on nodes and groups; `yeet` starts
animations from event handlers; a played session can be recorded and
then renders like any prepared scene.

## The idea

An interactive scene is the same scene model as every other scene, but
its timeline is written while it plays. `construct()` runs once: it
builds the scene and registers event handlers. Handlers start
animations with `yeet` at the moment their event happened. Played
without recording, nothing is kept; played with recording, the inputs
are saved, and preparing the scene replays them into an ordinary
`PreparedScene`, which renders offline (Cycles included), shows up in
the timeline and can be scrubbed.

```python
class Buttons(InteractiveScene):
    def construct(self):
        ball = Dot().move_to(UP * 2)
        panel = Group(Square(), Text("press"), name="panel")
        self.add(ball, panel)
        self.on(Key("space"), lambda event: self.yeet(ball.animate.shift(UP)))
        self.on(Click(panel), lambda event: self.yeet(Indicate(panel)))
        self.on(When(lambda: ball.get_center()[1] < -3), lambda event: self.yeet(FadeOut(ball)))
```

## Steps

### I1: `InteractiveScene`, events and `yeet`

- `InteractiveScene(Scene)`; `construct()` sets up nodes and calls
  `self.on(event, handler)`. Handlers get the event (its time, key,
  pointer position in world space, the node clicked).
- `yeet(*animations, run_time=None, rate=None) -> Running`: places the
  animations at the event's time with their own run time and does not
  wait (like `start(..., run_time=...)`). Plain changes (`ball.shift`)
  and regroups inside a handler happen at the event's time too: the
  compiler's cursor is set to it while the handler runs.
- Events: `Key(name, released=False)`, `Click(target=None)` (`target`
  a node or group; None: anywhere), `PointerMove()`, `When(condition)`
  (fires when the condition becomes true), `Every(seconds)`.
- Determinism: handlers may read values only through authoring reads
  (`get_center`, `authoring.current`), randomness only through
  `self.random` (seeded per scene). This is what makes a recording
  replay exactly.

### I2: a timeline that grows

- The compiler stays open after `construct()`; placements made later
  are appended.
- Core evaluator: `extend_track(slot, entries)` adds entries to the
  track a signal already has (today `add_track` only appends a new
  track, and a second track for one slot would fight the first).
  `ScenePlan.extend(placements)` adds tracks, entries, callbacks and
  new signals without building the plan again.
- New nodes or a regroup change the structure: only the scene graph is
  built again (the resolver then sends one `Reset`).

### I3: the live loop

Each tick, with `t` the live clock:

1. take the window's input events since the last tick (each with its
   own timestamp);
2. evaluate `When` conditions; one that flipped between the last tick
   and `t` is bisected to the moment it flipped (the same search
   `wait_until`/`take_while` will use while preparing);
3. run the handlers in time order, each at its event's time;
4. evaluate the plan at `t`, resolve, render, present.

Events are placed at their exact time, never at the frame boundary, so
a recording gives the same timeline at any frame rate.

### I4: click events on nodes and groups (picking)

- The renderer writes a pick layer next to color and depth: per pixel
  the uid of the leaf drawn there (frontmost, alpha above a threshold;
  masks honored, so a clipped-away part is not hit). Only while a
  window is live, only when a click handler exists.
- A click reads the pixel under the pointer (one small copy from the
  GPU), giving a leaf uid. The scene graph knows each node's holder at
  any time (the `parent` signals of regrouping), so the leaf's chain of
  groups at the click's time is known.
- Dispatch bubbles like the DOM: the handler of the leaf, then of each
  group above it, nearest first; a handler returning `True` stops the
  bubbling. `Click(group)` therefore fires for a click on anything the
  group holds at that moment, after regroups too.
- The event carries the hit node, the group the handler was bound to,
  and the world position (from the depth layer and the camera).
- Hover (`PointerEnter(node)` / `PointerLeave(node)`) uses the same
  layer, read every tick the pointer moved.

### I5: the native window

- Core: a winit window with a wgpu surface; the compositor's output is
  drawn into the swapchain directly (no copy to the CPU). The event loop
  owns the main thread; Python runs the tick in it (`window.run(tick)`
  calls back into Python once per frame with the input events).
- Resize and DPI follow the window; the scene's camera keeps its frame
  height.
- GPU choice as for rendering (`--gpu`).

### I6: recording

- `manimx play <Scene> --record` saves the inputs: per event its time
  and data (keys, pointer positions, clicked uids) in a file next to
  the scene (`recordings/<Scene>.json`), never animations (those cannot
  be saved).
- `prepare()` of an interactive scene with a recording replays it: runs
  `construct()`, then feeds the recorded events through the handlers at
  their times, and evaluates `When` conditions by stepping and
  bisecting. The result is a normal `PreparedScene`.
- Click events are recorded with their pixel position and their hit
  uid; replay uses the uid (a render at another size hits the same
  node).
- Fallback for handlers that are not deterministic (physics with wall
  clock steps): record the signals' values as keyframes instead
  (`Simulation` already bakes this way). Not the default.

### I7: CLI and UI

- `manimx play <Scene>`: live, nothing kept. `--record`: keep the
  inputs. `manimx render <Scene>`: renders the last recording.
- Later: the web UI lists recordings per interactive scene, lets one
  choose which take a clip uses.

## Tests

- a scripted input log gives the same `PreparedScene` at 30 and 60 fps;
- a `When` condition fires at the exact crossing (bisection);
- a `yeet` overlapping running animations adds up like `start`;
- `Click(group)` fires for a click on a member, also after the member
  moved into a nested group (regroup), and bubbling stops on `True`;
- a recording replays to the same frames.

## Order

I1, I2, I3 and I6 against scripted input first (no window needed), then
I5 the window, then I4 picking (needs the window's pointer).

## Open questions (one at a time, later)

- Should `yeet` of an animation on a signal another running animation
  holds replace it (games) or add up (as `start` does now)?
- Pause, slow motion, rewind while live (the timeline is data, so
  scrubbing back works; what happens to handlers then?).
- Recording takes as timeline clips: one scene, several takes.
