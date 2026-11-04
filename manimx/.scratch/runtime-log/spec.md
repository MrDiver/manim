# Spec: live manimx — presentations, interaction, Performances and the editor data model

Status: ready-for-agent

Sources: [map.md](map.md) (12 resolved decision tickets), [design.md](design.md), ADR-0001 (hexagonal runtime, two hosts), ADR-0002 (compile static, react with fragments), prototypes under `prototypes/`. Terms are those in `manimx/GLOSSARY.md`.

## Problem Statement

I write manimx scenes in Python and render them to video, retime them in the NLE `Timeline`, add voice takes and export to Kdenlive. But I cannot present with them. There are no clicks, no presenter view with notes, no widgets the audience can see me drag, and no games, whether inside a slide or on their own. When I give a talk, nothing records it, so I cannot turn the talk into a video, a transcript or an interactive tutorial afterwards.

Later I also want to fix motion by hand in a dope sheet and curve editor, and fly cameras along paths, without that ever rewriting my Python. Eventually I want to ship a browser playground. None of this may break what already works: offline video, retiming, voice takes, Cycles, and code-first use without any GUI.

## Solution

One runtime that every use case goes through. `construct()` still runs once, exactly as today, and nothing ever suspends it.

- **Holds:** `next_click(offline=1.0)` and `wait_for` hold the scene until an event arrives.
- **Handlers:** `self.on(input, fn)` compiles a **fragment** at "now" and appends it to the scene's growing `PreparedScene`.
- **Live parts:** `play_live(simulation)` runs a game on a fixed 60 Hz tick grid and records its values in chunks. It ends with a hold on its end event.
- **Replay:** inputs are stamped to ticks, so replaying them rebuilds the identical scene.

On top of that runtime:

- A **Presentation** is a scene whose `construct()` returns slide scenes. Any scene can be a slide or stand alone.
- Presenting writes a **Performance**: clicks, back-steps, inputs and raw audio.
- The Performance becomes an ordinary `Timeline`, so video, stems, the Kdenlive export and the transcript come for free.
- The **Player** plays a Performance and allows **Excursions** while paused.
- Hand edits live in a sidecar edit layer (`edits/<Scene>.json`) and are never written back to Python.
- Views (audience view, presenter view, Player, later the dope sheet) reach the core only through the ADR-0001 port. So the same views run in the **Local app** (WebSocket) and in the **Browser app** (in-page calls).

## User Stories

### Code-first and existing behaviour
1. As a scene author, I want every existing scene to render exactly as today, so that the new runtime costs me nothing.
2. As a scene author, I want to render a scene from Python without any GUI, so that scripts and CI keep working.
3. As a scene author, I want NLE retiming, `set_speed`, voice takes, cues and the Kdenlive export to keep working on ordinary scenes, so that my editing workflow survives.
4. As a scene author, I want Cycles rendering unchanged, so that high-quality output still works.
5. As a scene author, I want scrubbing anywhere behind "now" to be pure data, so that seeking stays instant.
6. As a scripter, I want to drive a `SceneRunner` and a `PresentationRunner` from Python, sending inputs and advancing time, so that I can test and automate interactive scenes.

### Clicks and presentations
7. As a presenter, I want `self.next_click()` inside a scene, so that I can build a slide step by step.
8. As a presenter, I want `next_click(offline=1.0)` to become a wait of that length in offline renders (0 skips it), so that the same scene exports to video.
9. As a presenter, I want to write a `Presentation` whose `construct()` returns slide scenes, so that my slides are reusable scenes.
10. As a scene author, I want any scene to work both as a slide and on its own, so that I can compose talks from components.
11. As a presenter, I want "next" to advance to the next click and, after the last click, to the next slide, so that one key drives the talk.
12. As a presenter, I want "back" to undo one step (one click, one button press; a game counts as one step), and at a slide's start to show the previous slide as I left it, so that I can show the last step again as in a slideshow program; coming forward to a slide starts it from its beginning. (Changed 2026-11-04.)
13. As a presenter, I want going back to be recorded as a back-step rather than rewinding time, so that the record of the talk only moves forward.
14. As a presenter, I want returning to a slide to continue its own clock where I left it, so that slides keep their state.
15. As a presenter, I want speaker notes taken from the slide scene's docstring, so that notes live next to the code.
16. As a presenter, I want a full-screen audience view, so that the audience sees only the slide.
17. As a presenter, I want a presenter view with the current slide, the next slide, notes and a timer, so that I can present like in PowerPoint.
18. As a presenter, I want slide pictures in both views to come from the manimx renderer, with notes, timer and controls as an HTML shell, so that the views are faithful and simple.
19. As an author, I want to render a whole Presentation offline without recording a talk, so that I get a plain video of the deck.

### Widgets and handlers
20. As an author, I want widgets (Slider, Button, Toggle) that are nodes owning a value signal, so that they draw and animate like anything else.
21. As an author, I want continuous reactions written as `DerivedSignal`s of a widget's value, so that dragging a slider updates the scene with no handler code.
22. As an author, I want discrete reactions via `self.on("widget:<name>", fn)` or `self.on("key:space", fn)`, so that inputs can trigger animations.
23. As an author, I want what a handler plays to start at the moment of the input, using the normal authoring API, so that I don't learn a second API.
24. As an author, I want a handler to be able to add new nodes, so that reactions can create objects.
25. As an author, I want a fragment placed during a hold to extend that hold, so that reactions don't get cut off.
26. As an author, I want later static animations on the same signal to start from wherever the fragment left the value, so that reactions and the script compose.

### Games
27. As an author, I want `play_live(simulation)` to run a game that steps every tick and sets signals directly, so that I can build games in manimx.
28. As an author, I want a game to end on its own `<name>:end` event, so that the scene can continue after it.
29. As an author, I want to put code that depends on the game's outcome in a handler on its end event, so that the outro sees the real result.
30. As an author, I want a clear error when a static animation overlaps a live part's segment, so that I understand the rule.
31. As a player, I want the same game scene to run standalone on a wall clock, so that games are not limited to talks.
32. As a presenter, I want the same game as a slide, so that my audience can watch or play it during a talk.
33. As an author, I want per-tick cost to stay flat however long the game runs, so that long games stay smooth.
34. As an author, I want a recorded game to scrub exactly (recorded every tick by default), so that the replay matches what happened.

### Determinism and recording
35. As a user, I want the same inputs (tick, name, value) to always rebuild the same `PreparedScene`, so that replay is trustworthy.
36. As a presenter, I want my talk recorded as a Performance with visits, clicks, back-steps, inputs and raw audio, so that nothing is lost.
37. As an author, I want to save the inputs of a scene run as an `InputTake` in `takes/<Scene>.json` and choose one per scene, like voice takes, so that I can perform a game once and render it later.
38. As an author, I want keyframes to stay separate from takes, so that hand edits and performed input don't get mixed up.

### Performance export and editing
39. As a presenter, I want `Performance.timeline()` to give an ordinary `Timeline` with one clip per visit, so that all NLE tools apply.
40. As a presenter, I want to render the Performance to video with its audio, so that the talk becomes a lecture video.
41. As a presenter, I want stems and the Kdenlive export from a Performance, so that I can edit the talk in Kdenlive.
42. As a presenter, I want a transcript generated from the raw audio, so that I can ship captions or edit by text.
43. As an editor, I want clicks stored as audio marks, so that cutting pauses out of the audio tightens the picture with it.
44. As an editor, I want `set_speed` and `set_scale` on a visit to scale only the played pieces while the holds absorb the difference, so that the picture never runs ahead of my voice.
45. As an editor, I want a mark inside cut-away audio to snap to the join, so that cuts never break the picture.
46. As an editor, I want emits, cues and sounds carried per visit, so that exported clips are complete.
47. As an editor, I want a visit to be one clip that moves as a whole, so that rearranging is simple.

### Player and Excursions
48. As a pupil, I want to play a Performance like a video with its audio, so that I can watch the lesson.
49. As a pupil, I want to pause and play with the widgets and games of the slide on screen, so that the lesson is interactive.
50. As a pupil, I want pressing play to throw away my Excursion and return to exactly what the Performance shows, so that I can't break the lesson.
51. As an author, I want Excursions never saved, so that there is nothing to manage.
52. As a pupil, I want frames after resuming to be pixel-identical to the recording, so that the Player is faithful.

### Cameras and outputs
53. As an author, I want cameras as nodes (`add_camera(Camera("close"))`) animated like anything else, so that camera work is ordinary animation.
54. As an editor, I want each clip to choose a camera, or follow the `active_camera` signal, so that I can do NLE multicam from one scene.
55. As an author, I want several clips of the same scene in one Timeline, so that multicam works.
56. As a presenter, I want `cut_to(name)` live, recorded and replayed, so that I can switch cameras during a talk.
57. As a user, I want each window or file to be its own `Output` (clip, camera, size, time offset), so that the audience and presenter views render independently.

### Editor data model
58. As an animator, I want to keyframe any signal of any node in a dope sheet or curve editor, so that I can fix motion by hand.
59. As an animator, I want my keys tied to a stable `NodeKey` (the explicit name, else `Class#n`, else camera), so that they survive code edits.
60. As an animator, I want keys whose node disappeared to become orphans I can reattach, never silently dropped, so that I don't lose work.
61. As an animator, I want ABSOLUTE curves to override the code and RELATIVE curves to add on top of it, so that I can choose per curve.
62. As an animator, I want hand edits stored in `edits/<Scene>.json` and never written to Python, so that my code stays mine.
63. As an animator, I want every edit to be an undoable `SetKeys` command, so that undo works the same from any view.
64. As an animator, I want edits to change the live timeline at once, so that I see the result immediately.
65. As an animator, I want camera paths (`CameraPath`: a path node plus a progress curve), so that a camera can follow a drawn path.
66. As an animator, I want gizmos later to send the same `SetKeys`, so that viewport editing needs no new data model.

### Hosts and browser
67. As a user, I want the Local app to do all heavy work and serve its views as web pages, so that rendering runs natively.
68. As a view author, I want views to talk only through the port (Frame, LogGrown and Changed down; Input, UICommand, Next and Back up), so that a view never knows its host.
69. As a learner, I want a Browser app (Pyodide, WebGPU) with a code editor, the playground and the Player, so that people can try manimx with no install.
70. As a maintainer, I want the browser to need nothing beyond calling `advance(now)` on each animation frame, so that the same Python runs in both hosts.

## Implementation Decisions

**Runtime (ADR-0002).** Nothing suspends. `construct()` runs once, and ARCHITECTURE §13 "Two passes" stays, extended with fragments appended later.

**`SceneRunner`** is the deep module and the main seam:

```python
# shape from the prototypes
runner = SceneRunner(scene, clock=VirtualClock())   # or WallClock()
runner.send(Input("key:space", value=None))         # stamped to the next tick
runner.advance(to=t)                                # ticks, handlers, live Simulations
runner.live_frame()                                 # frame at now
runner.prepared                                     # the growing PreparedScene
runner.inputs                                       # [(tick, name, value)]
```

It hides:
- the fragment compiler continuation (cursor at "now")
- reserved order ranges per fragment and live part
- hold extension
- live ticks and `RecordedChunk` appends
- lazy plan sync

`SceneRunner(VirtualClock)` with no inputs must equal `Scene.prepare()`. `prepare()` is reimplemented on top of it.

**Growing `PreparedScene`:**
- Fragments and chunks are only ever appended, and a frontier marks "now".
- `placement.order` must be unique across the whole scene. Assert it in plan building, because equal orders cross-wire contributions today.

**Live parts:**
- `play_live` reserves an order range, ticks at 60 Hz, sets `RootSignal`s directly, and appends one `Keyframes` placement per touched signal every `chunk_ticks` (default 30).
- Games record every tick by default.
- Its segment ends with a hold on `<name>:end`.
- No static animation may overlap a live segment. This is enforced, with a clear error.

**Widgets:**
- A widget is a `Node` owning a value `RootSignal`.
- `Input("widget:<name>", v)` makes a one-placement fragment.
- Continuous reactions use `DerivedSignal`; discrete reactions use `on()`.

**Presentation and runner:**
- `Presentation.construct()` returns slide instances.
- `PresentationRunner` routes inputs:
  - `next` goes to the next click hold, or to the next slide
  - `back` adds a back-step and undoes the slide's last step (a click, a widget input, a game's start), showing the slide just before it; with no step left it goes to the previous slide as it was left (changed 2026-11-04)
  - everything else goes to the current slide
- Entering a slide forward starts it from its beginning on a fresh instance. Every back starts a new visit rebuilt from the kept inputs, entered at its clock's time. The Performance keeps inputs per visit.
- Each visit has its own clock.
- `presenter_view(...)` returns plain data: current slide, next slide, notes, elapsed time.
- `offline_timeline()` renders a deck without a Performance.

**Performance:**
- It holds visits, `PerformanceEvent`s on the presentation clock, each slide's inputs, and raw audio.
- `timeline()` gives one `Clip` per visit, reusing the recorded Logs without replaying, and carries emits, cues and sounds per visit.
- Holds are audio marks, so a visit contains only played pieces.

**Timing core changes:**
- `Clip.start_event` plus an offset
- `AudioClip` marks merged into word events, with the cut-away snap
- zero-length live segments become pieces of their own

**Player:**
- Pause at t forks a `SceneRunner` by replaying that slide's inputs up to t. That fork is the Excursion.
- Play drops the fork.

**Takes:** `InputTake(name, inputs, end, tick_rate)` and `SceneTakes` are stored in `takes/<Scene>.json`.

**Cameras and outputs:**
- Cameras are nodes: `Scene.add_camera`, and `PreparedScene.cameras[0]` is the scene camera.
- `Clip.camera` is a name, or None to follow `active_camera`.
- `cut_to` appends a SetValue at now.
- `Output(name, clip, camera, pixel_width, pixel_height, time_offset)`, each with its own pipeline.
- Core changes:
  - read all cameras in the plan
  - `ScenePlan.frame_at(camera=)`
  - drop the one-clip-per-scene check in `Timeline.add`

**Edit layer:**
- `NodeKey` resolution, with orphans.
- `EditCurve`: ABSOLUTE curves splice in by time; RELATIVE curves go last on the track.
- Commands: `SetKeys` (its inverse is the old keys) and `RemoveCurve`.
- `CameraPath` drives the camera through a `DerivedSignal`.
- A `Node.named` flag replaces uid-pattern sniffing.

**Rust core:**
- `Evaluator.add_signals` / `add_entries` / `replace_track`, with per-track stale marks
- `SceneGraph.add_nodes` / `add_roots` / `add_child` and `ScenePlan.append`
- a dirty-slot list kept by `set`
- a `FrameState` that carries versions
- `Change::Remove` and `Change::Move` in the world contract

**Hosts (ADR-0001):**
- One port, two adapters: the Local app over a WebSocket (replacing the long-poll) and the Browser app over in-page calls plus `BroadcastChannel`.
- The GUI is an HTML shell, and all scene pictures come from the renderer.

**Roadmap (build order):**

| Phase | What it delivers |
|---|---|
| 0 | Foundation: `SceneRunner(VirtualClock)` behind `prepare()`, unique orders, all current tests green |
| 1 | Present mode: `next_click`, Presentation, PresentationRunner, Performance recording, `WallClock`, WebSocket adapter, audience and presenter views |
| 2 | Interaction: `on()` and fragments, widgets, `play_live`, Rust append paths |
| 3 | Performance export: timeline, audio marks, carried sounds and cues |
| 4 | Dope sheet and curves: the edit layer |
| 5 | Viewport: `CameraPath`, gizmos, world Remove and Move, cameras and outputs |
| 6 | Browser app: Player, then the playground |

## Testing Decisions

- **Good tests check behaviour you can observe through the seam:** values or frames at a time, the recorded inputs, the resulting `Timeline`. They never check internal order ranges or plan internals.
- **Main seam: `SceneRunner` and `PresentationRunner` on a `VirtualClock`.** Each test builds a scene, sends inputs stamped to ticks, calls `advance`, and asserts sampled signal values or rendered frames. Nearly every story can be tested here:
  - determinism (the same inputs give equal prepared scenes)
  - handlers, holds, games
  - back-steps
  - Player forks and resume
  - takes
- **The phase-0 gate:** for every example and project scene, `SceneRunner(VirtualClock)` with no inputs equals `prepare()`. Compare by node order, because the order of `plan.signals` varies. Very large scenes like Dice can be marked slow.
- **Second seam: `Performance.timeline()`, an ordinary `Timeline`.** Existing NLE, timing, voice and Kdenlive tests are the prior art. Tests cover:
  - audio-mark retiming (speed, scale, moves, cuts)
  - multicam clips
  - carried emits, cues and sounds
- **Edit layer:** tests go through `SetKeys` and its inverse plus sampling, including orphans after code edits.
- **Rust core appends:** tests through the Python bindings. An append must give the same samples as a full rebuild.
- **Views and the port:** a test sends messages to the port's in-page adapter and checks the replies. No browser tests are needed before phase 6.
- **Prior art:** the prototype tests in `.scratch/runtime-log/prototypes/` (fragments, games, presentation, live, edit-layer, takes, cameras, 70 tests). Port them as the first tests at each phase. Tests read only fixtures under `tests/`.
- **GPU:** run tests with the Intel `VK_ICD_FILENAMES`.

## Out of Scope

- Trunk (community manim). This is manimx only.
- Writing anything back to Python source.
- The UX details of the editor (panel layout, gizmo look). Only the data model is in scope.
- Saving Excursions.
- Greenlet, generators, threads, or JSPI-based suspension.
- A code editor in the Local app.
- LaTeX.

## Further Notes

- **Open issues to settle during the phases:**
  - the non-owning selection in the world contract
  - detecting an `InputTake` that no longer fits edited code
  - a take cut off mid-game
  - audio take file naming
  - widget error messages
  - world-space authoring inside regrouped nodes
- **Unverified:** the ticket 12 claim about JSPI coverage. It doesn't matter, because nothing needs JSPI.
- **Measured costs:**
  - fragment: 0.2 ms for 10 nodes, 5–23 ms for 5k nodes
  - full plan rebuild: 50 ms for 1k nodes, 0.6 s for 10k, which is why appends are needed
  - game tick: 0.01–0.04 ms for 10 nodes, 1–3 ms for 1k
  - multicam (2k nodes): 1.65 ms for 1 clip, 3.0 ms for 4
