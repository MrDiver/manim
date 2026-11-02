# manimx live architecture: compile static, react with fragments

Status: proposal from the autonomous session of 2026-11-02, pending the user's review. Built on these prototypes, all under `prototypes/`:

| Prototype | Tests | What it shows |
|---|---|---|
| `fragments/` | 10 | handlers, next_click, ticks, replay, retiming |
| `games/` | 5 | live Simulation with flat per-tick cost |
| `presentation/` | 9 | Performance, real render, Kdenlive export, Player with Excursion |
| `edit-layer/` | 5 | keyframes over code, stable keys |
| `evaluator/` | — | core costs and the append proposal |

Terms are the ones in `manimx/GLOSSARY.md`. Hosts and ports follow `docs/adr/0001`.

---

## 1. The idea in one paragraph

Nothing ever suspends. `construct()` runs once to its end, exactly as today, and produces a `PreparedScene`. Everything that waits on the outside world is either:

- a **hold**: a `Segment` that waits for an event (`wait_for`, `next_click`). This mechanism already exists.
- a **reaction**: a handler that runs when an input arrives and compiles a **fragment** at "now" with the normal authoring API.

A **live Simulation** (a game) is a reaction that runs on every tick and records its values in chunks. The scene's `PreparedScene` only grows, and behind "now" it is pure data. So scrubbing, `Timeline` retiming, voice takes, Kdenlive, Cycles and offline rendering all keep working unchanged.

Inputs are stamped onto a fixed tick grid. Replaying the same inputs on a virtual clock rebuilds the identical `PreparedScene`. That one property gives three features:

- the Player
- Excursions
- turning a recorded talk into a video

Greenlet, generators and threads are all unnecessary, so the browser app (Pyodide) runs the same code.

> ARCHITECTURE §13 "Two passes" **stays**. Pass 1 (compile) gains a continuation: fragments appended later. Pass 2 (evaluate anywhere) is untouched behind "now".

## 2. What a scene author writes

```python
class Quiz(Scene):
    """Speaker notes: ask the class first, then reveal."""   # docstring = notes

    def construct(self):
        square = Square()
        self.play(FadeIn(square))
        self.next_click()                         # hold; offline: wait(1.0)
        self.play(square.animate.shift(RIGHT))

        speed = Slider("speed", 0.0, 2.0, value=1.0)   # widget: a node + a RootSignal
        self.add(speed)
        square.rotation.derive(lambda t, s=speed.value: t * s)  # continuous: DerivedSignal

        self.on("key:space", lambda: self.play(Indicate(square)))  # discrete: fragment at now

        self.play_live(Pong(paddle, ball))        # game: live Simulation until "pong:end"
        self.on("pong:end", self.outro)           # code that depends on the outcome

    def outro(self):
        self.play(FadeOut(self.ball))
```

Rules for authors:

1. Static code describes everything that does not depend on live input. It is laid out once, as today.
2. Anything that depends on a live outcome goes in a handler on the event that ends that live part (`self.on("pong:end", ...)`). Static code written after a live part was authored before the game was played, so absolute values computed while authoring (`move_to`) would be stale. Relative animations compose correctly either way.
3. `next_click(offline=1.0)`. Live, it holds for a click. Offline, it becomes a wait of `offline` seconds (0 skips it).
4. A scene with no live input behaves exactly like today's scene. Every existing scene keeps working.

## 3. Modules

```
             up: Input, UICommand                  down: Frame, LogGrown, Changed
 Views ─────────────── port (ADR-0001) ─────────────────────────────── Views
                           │
              ┌────────────┴─────────────┐
              │   PresentationRunner     │  slides, next/back, writes Performance
              └────────────┬─────────────┘
              ┌────────────┴─────────────┐
              │      SceneRunner         │  clock, tick grid, handlers, live Simulations
              └────────────┬─────────────┘
                     appends fragments / RecordedChunks
              ┌────────────┴─────────────┐
              │ PreparedScene (grows)    │  pure behind now; + EditLayer merged
              └────────────┬─────────────┘
               ScenePlan.append / Evaluator.add_entries (Rust)
                           │
   Timeline / Clip (NLE) ──┴── Performance.timeline() ── FrameSource ── drivers.render, export_session
```

### 3.1 `SceneRunner` (deep: small interface, all timing behind it)

```python
runner = SceneRunner(scene, clock=VirtualClock())   # or WallClock()
runner.send(Input("key:space", value=None))         # stamped to the next tick
runner.advance(to=t)                                # runs ticks, handlers, live Simulations
runner.live_frame()                                 # frame at now from current values
runner.prepared                                     # the growing PreparedScene
runner.inputs                                       # the recorded inputs (tick, name, value)
```

What it hides:

- `SceneCompiler` continuation: a fragment compiler whose cursor is at "now"
- unique placement orders: each fragment and live part gets a range of orders reserved for it
- segment holds and extension: a fragment placed during a hold extends that hold
- live Simulation ticks
- `RecordedChunk` appends, every `chunk_ticks` (default 30)
- syncing the plan lazily, only when something reads behind "now"

**The determinism contract:** for one scene, the same inputs (tick, name, value) always produce the same `prepared`. Prototype tests cover this in `fragments/` and `games/`.

**Clock adapters:**

- `VirtualClock` (offline, tests, replay, Player forks). With no inputs it gives exactly `Scene.prepare()`. That is the phase-0 regression gate.
- `WallClock` (present mode, standalone games). It maps real time to ticks.

### 3.2 Growing `PreparedScene` (ticket 02: grow it)

- Fragments and chunks are only ever appended. `duration` and `segments` can grow. A **frontier** marks "now", and everything before it is final.
- **Ordering rule:** a fragment enters authoring order at "now". Later static placements on the same signal still run and start from wherever the fragment left the value.
- `placement.order` must be **unique across the whole scene**. The edit-layer prototype found that the core cross-wires contributions with equal orders (`plan.py` keys contributions by order).

### 3.3 Live Simulation (games)

- `play_live(simulation)` reserves an order range and ends its segment with a hold on `<name>:end`.
- Each tick runs `step(dt)`, which sets `RootSignal`s directly. The live frame is read from the current values.
- Every `chunk_ticks`, one `Keyframes` placement is appended per signal that was touched in that chunk. Cost stays flat over time: 10 nodes take about 0.03 ms per tick, 1000 nodes 1–3 ms.
- **The scrubbing error depends on `keyframe_rate`.** At 20 keyframes per second the largest error was 0.133 units, at bounces. At the full tick rate (60 Hz) it is exact. **Default: record every tick for games.** It costs more memory but needs no interpolation.
- A game is just a scene that calls `play_live`, so the same scene works standalone and as a slide.

### 3.4 Widgets

A widget is a `Node`, for example `Slider`, `Button` or `Toggle`, that owns a `RootSignal` (its value). An `Input("widget:<name>", value)` sets that signal at "now" as an instant placement, which is a fragment of one placement.

- **Continuous reactions** come from `DerivedSignal`s of the value, with no handler at all.
- **Discrete reactions** come from `self.on("widget:<name>", fn)`.

Views draw widgets the same way as any node, and a view sends inputs when a widget is clicked or dragged.

### 3.5 Presentation, Performance, Player

`Presentation.construct()` returns slide scene instances. `PresentationRunner` routes the inputs:

- `next` advances to the next click hold, and from the last one to the next slide
- `back` adds a back-step and shows the previous slide at its last state (the end of its Log)
- all other inputs go to the current slide

**Slide clocks:** each slide has its own clock that only runs while the slide is shown. Going forward again continues the slide where it was left.

A **`Performance`** holds:

- the visits
- the `PerformanceEvent`s (clicks, back-steps, slide changes, inputs), on the presentation's clock
- each slide's inputs
- the raw audio

**`Performance.timeline()`** builds one `Clip` per visit. That makes it a normal `Timeline`, which gives:

- `drivers.render`, stems and the Kdenlive export
- the transcript through `voice.transcribe`
- NLE retiming

A **`Player`** plays that `Timeline` with the audio.

- **Pause at t** forks a `SceneRunner` for the slide shown at t by replaying that slide's inputs up to t. This is the **Excursion**, and it takes new inputs.
- **Play** drops the fork and goes back to the Performance at t.

**Offline rendering of a presentation** needs no Performance. Each `next_click` becomes its offline wait, and the slides become clips one after another (`offline_timeline`).

**Speaker notes** come from the slide's docstring. `presenter_view(performance or runner)` returns plain data (current slide, next slide, notes, elapsed time) for the presenter view.

### 3.6 Edit layer (dope sheet, curves, camera paths)

- **`NodeKey`**: the node's explicit `name` if it has one, otherwise `<Class>#<n>` in hold order, and `camera` for the camera. Keys that no longer resolve become **orphans** that the UI shows for reattaching; they are never dropped.
- **`EditCurve`**: keyed values on one signal of one `NodeKey`.
  - ABSOLUTE overrides the code's value and holds its last value until code changes the signal again.
  - RELATIVE adds an offset to what the code does.
- Curves are spliced into the `SignalTrack` by time. Live fragments use the same `SignalTrack.insert`.
- **Storage:** a sidecar `edits/<Scene>.json` next to `manimx.json`. It is never written back to Python.
- **Commands:** `SetKeys`, a `UICommand` whose inverse is the old keys, plus `RemoveCurve`.
- **Camera paths:** `CameraPath`, a path node plus a progress `EditCurve`, drives the camera through a `DerivedSignal`.
- **Gizmos** are later views that send `SetKeys` as well.
- **Needed:** a `Node.named` flag, because the prototype detects a default name from the uid pattern.

### 3.7 Ports and hosts (ADR-0001)

- **Down:** `Frame`, `LogGrown`, `Changed`.
- **Up:** `Input`, `UICommand` (with the route-free apply/inverse pair, report 1 candidate 2), `Next`/`Back`.

There are two adapters:

- **Local app:** WebSocket, replacing the long-poll.
- **Browser app:** in-page calls plus `BroadcastChannel`.

A Python script uses `SceneRunner`, `PresentationRunner` and `drivers.render` directly.

**Pyodide:** nothing suspends, so the only thing the browser needs is an event loop that calls `runner.advance(now)` on each `requestAnimationFrame`. `run_sync` and JSPI are not needed at all.

## 4. Core (Rust) work, from the measurements

| Need | Why | Proposal |
|---|---|---|
| Append slots and entries | A full plan build takes 50 ms for 1k nodes and 0.6 s for 10k, too slow per fragment | `Evaluator.add_signals(kinds, values) -> first_slot`, `Evaluator.add_entries(slot, base, entries)`, with a per-track `stale` mark instead of a full fold |
| Append nodes | Handlers that add nodes force a rebuild | `SceneGraph.add_nodes`, `add_roots`, `add_child`; `ScenePlan.append(fragment)` |
| Replace a track's tail | Each plan sync re-adds tracks, and the old copies stay in memory | `Evaluator.replace_track` (or `add_entries`) |
| Changed-signal record | Checking every signal's version per keyframe dominates the cost at 1000 nodes | a dirty-slot list kept by `set` |
| Live frame state | The live frame is rebuilt every tick | a `FrameState` updated slot by slot |
| World: removing and moving | A regroup or removal forces `Reset` | `Change::Remove{places}`, `Change::Move{from, to}`; removed nodes are hidden, and a deferred `compact()` cleans up |
| Unique orders | Equal orders cross-wire contributions | assert uniqueness in `plan.py`; reserve order ranges |

## 5. Every use case

| Use case | How it works |
|---|---|
| Offline video as today | `SceneRunner(VirtualClock)` with no inputs gives the same result as `prepare()` |
| NLE retiming, voice takes, cues, Kdenlive | unchanged; segments and holds keep the split markers |
| NLE for presentations | `Performance.timeline()` and `offline_timeline()` are ordinary Timelines |
| Presentation features inside the NLE | `next_click` is a hold, so it stays an editable event in the NLE |
| Clicks and builds | `next_click(offline=1.0)` |
| Back | appends a back-step; the previous slide is shown at its last state |
| Widgets | a value signal, `DerivedSignal`s, `on(...)` handlers |
| Games as slides | `play_live` plus a handler on the end event |
| Standalone games | the same scene under `SceneRunner(WallClock)` |
| Recording a talk with audio | `Performance` |
| Turning a talk into a video, Kdenlive or a transcript | `Performance.timeline()` passed to `drivers` and `voice` |
| Player and Excursion | replay forks; the Performance is read-only |
| Dope sheet, curves, camera paths | `EditLayer`, `SetKeys`, `CameraPath` |
| Browser app | the same code, with `advance(now)` called on each animation frame |
| Cycles | unchanged: it renders a Timeline |

## 6. Known gaps (from the prototypes)

- Exported clips of a Performance drop emits, cues and any sound that started before the visit. These must be carried over per visit.
- `Clip.move` on a multi-part visit moves only its first part. A visit should be one clip with internal holds.
- Building `Performance.timeline()` replays each slide once per visit. It should reuse the Log recorded live.
- No static animation may overlap a live Simulation's segment. This is enforced, but a better error message is needed.
- Widgets as nodes have not been prototyped yet (the integration prototype covers them).

### Corrections from the integration prototype (`prototypes/live/`, 28 tests pass)

- §3.3: a live frame built from `FrameState(kinds, values)` goes stale after the first frame, because the core caches nodes by version and every version was 1. **The core needs a FrameState that carries versions.** The prototype works around it by building a new SceneGraph per frame.
- §3.6: RELATIVE edit curves spliced in by time get overridden by later ABSOLUTE code. **RELATIVE curves go last on the track.** ABSOLUTE curves splice in by time.
- `Clip.set_speed` on a Performance timeline collapses a visit's holds (see §6). `move` and `set_scale` work.
- Core: the order of `plan.signals` changes between prepares. Tests compare by node order.
- §6 gaps 1–3 are **fixed** in the prototype:
  - a visit is one Clip, its pieces chained through emits
  - emits, cues and sounds are carried per visit
  - `Performance.timeline()` reuses the recorded Logs without replaying
- Phase-0 gate: 16 example and project scenes give identical values through `SceneRunner(VirtualClock)` and `prepare()`. Dice is skipped because it needs more than 17 GB for two prepares.

### 3.8 Retiming a Performance (agent G, `live/audio_sync.py`, 5 new tests)

A hold is the presenter talking, so it is **audio time, not picture time**. The design follows the voice model that already exists, where a script's words are events at seconds of a sound.

- A visit clip contains only played pieces. Each click becomes an **audio mark**: an event at a second of the Performance audio.
- A piece that resumes after a click waits for its mark. The visit's entry is a mark too.
- `set_speed` and `set_scale` scale only played pieces, and the holds absorb the difference. A piece slowed past its click starts late, never early.
- Moving or trimming the audio clip moves the marks, and the picture follows. A mark inside audio that was cut away snaps to the join. "Make the talk faster" means cutting pauses out of the audio.
- `Clip.move` shifts a visit by an offset from its mark.
- **Core `timing.py` changes needed:**
  - `Clip.start_event` plus an offset, placed in `Timeline._place`
  - `AudioClip` marks merged into `word_events`, with the cut-away snap
  - zero-length live segments (such as the jump at a game's end) become pieces of their own

### 3.9 Cameras and outputs (agent I, `prototypes/cameras/`, 4 tests pass)

- **Cameras are nodes.** `Scene.add_camera(Camera("close"))` puts the camera's signals on the timeline. It is animated like any node and never drawn. `PreparedScene.cameras[0]` is `Scene.camera`, and a camera's NodeKey is its name.
- **Camera per clip.** `Clip.camera` is a camera name, or None to follow the discrete `active_camera` signal. Several clips of one PreparedScene give an NLE multicam.
  - The check in `Timeline.add` that refuses a second clip of the same scene is outdated and should go. Evaluation and snapshot happen in one step, so sharing a scene is correct.
  - Each clip is evaluated on its own. Measured on 2,000 squares: 1 clip takes 1.65 ms, 2 clips 1.95 ms, 4 clips 3.0 ms.
- **Live cut.** `cut_to(name)` appends a SetValue to `active_camera` at now. It is a fragment, so it is recorded and replays.
- **Outputs.** A `Frame`'s views are drawn into one picture with one `RenderConfig`. So each window or file is its own **`Output(name, clip, camera, pixel_width, pixel_height, time_offset)`** with its own pipeline:
  - the audience view is one Output
  - the presenter view is the current-slide Output plus a next-slide Output, which is the same scene at a later time
- **Core changes:**
  - `plan._readable_signals` must read all cameras
  - `ScenePlan.frame_at(..., camera=)`
  - drop the one-clip-per-scene check in `Timeline.add`

## 7. Build order (unchanged roadmap, sharper steps)

0. **Foundation.**
   - `SceneRunner(VirtualClock)` replaces `prepare()` internally.
   - Placement orders become unique.
   - Gate: all current tests and examples pass.
1. **Present mode.**
   - `next_click`, `Presentation`, `PresentationRunner`, `Performance`
   - `WallClock`
   - the WebSocket adapter, the audience view and the presenter view
2. **Interaction.**
   - `on(...)` and fragments
   - widgets
   - `play_live` with `RecordedChunk`
   - core appends: `add_entries`, `add_nodes`, the dirty-slot list
3. **Export.**
   - `Performance.timeline()` with emits, cues and sounds carried per visit
4. **Dope sheet and curves.**
   - `EditLayer`, `SetKeys`, `Node.named`
5. **Viewport.**
   - `CameraPath` and gizmos
   - world `Remove`/`Move`
6. **Browser app.**
   - the in-page adapter, Pyodide, the WASM core
   - the Player, then the playground
