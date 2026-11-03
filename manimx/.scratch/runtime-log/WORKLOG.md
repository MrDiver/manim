# Worklog: autonomous session, 2026-11-02

The user is away for 8 hours. The task is to make the architecture fit every use case without greenlet, with prototypes, tests and documentation. No questions to the user.

## Starting point

- greenlet does not run under Pyodide (ticket 12). Suspending `construct()` is therefore not portable.
- Key observation from reading `animation/scene.py`: `wait_for(event)` **never suspended `construct()`**. It closes a `Segment`, and the `Timeline` holds until the event fires (`Timeline.live`, `fire`). So clicks (`next_click`) need no suspension at all; they are segments waiting on click events.
- Suspension was only ever needed where code *reacts to input values*. Hypothesis: express those reactions as **handlers** that compile **fragments** at "now", plus **per-tick handlers** for games. Then nothing ever suspends, the design runs identically in Pyodide, and determinism comes from stamping inputs onto ticks.

## Plan (subagents, to keep the main context small)

| # | Agent | Folder | Question |
|---|---|---|---|
| A | fragments | `prototypes/fragments/` | Does "compile static, react with fragments" work on the real classes? Determinism, interplay with static placements, costs, NLE retime |
| D | evaluator | `prototypes/evaluator/` | Can the Rust plan and world take appends incrementally? Numbers and a proposal |
| E | edit-layer | `prototypes/edit-layer/` | Keyframe layer over code, stable node identity, merge rule, storage, undo |
| B | presentation | `prototypes/presentation/` | Presentation runner, Performance, back-steps, export via FrameSource/Kdenlive, Player and Excursion (after A) |
| C | games | `prototypes/games/` | Game loop in a slide and standalone, cost per tick (after A and D) |

The shared brief is in `prototypes/BRIEF.md`.

## Log
- **D evaluator, done.** No append support yet, but the gap is small. A full plan build takes 50 ms for 1k nodes and 0.6 s for 10k, while `state_at` is microseconds to milliseconds. So appending is required for games (a rebuild per tick would be impossible) and nice to have for slide clicks. Proposal in `prototypes/evaluator/FINDINGS.md`.
- **E edit layer, done.** 5 tests pass.
  - `NodeKey` is the node's explicit name, else `Class#n`; keys that no longer match come back as orphans.
  - Curves splice into the `SignalTrack` by time; ABSOLUTE overrides, RELATIVE adds an offset.
  - Stored in the sidecar `edits/<Scene>.json`, edited through the `SetKeys` UICommand.
  - **Found a real bug class:** placement orders must be unique scene-wide. Two placements with the same order cross-wired curves in the core. Fragments and edits both need it.
- **A fragments, done.** 10 tests pass. Handlers, `next_click`, 60 Hz ticks, deterministic replay and NLE retiming of a grown scene all work on the real classes. Discrete fragments are cheap (sub-ms for small scenes).
  - **Problem:** writing each game tick as track entries grows quadratically: 18 ms per tick by tick 600 even with 10 nodes.
  - **My conclusion:** a game must not write its ticks into tracks. The design already has the right tool, `Simulation`, which runs `step(dt)` and records values only at `keyframe_rate` as a `Keyframes` contribution. So a game is a **live Simulation**:
    - its `step` sets signals directly (immediate, cheap)
    - a recorder appends one `Keyframes` chunk per signal every N ticks, giving amortized O(1) per tick
    - the Log stays scrubbable, and its entries grow only with seconds played, not with ticks
    - live view uses current values; behind "now", the chunks
  - Next: agent C prototypes exactly this, and agent B does the presentation side.
- **B presentation, done.** 9 tests pass, including a real GPU render: `prototypes/presentation/out/performance.mp4` (I checked one frame, the square is drawn) plus the `.otio` and stems exports.
  - `Performance.timeline()` (one Clip per visit) feeds `drivers.render`, `stems` and `export_session` unchanged, and stays editable in the NLE.
  - The Player forks the slide by replaying its inputs, and resume matches the original frames.
  - Decision: each slide has its own clock that runs only while it is shown. Back jumps the previous slide to its Log's end; forward continues where it was.
  - Gaps: emits, cues and sounds that span a visit are lost in the exported clips. Building the Timeline replays the slide once per visit.
- **C games, done.** 5 tests pass. Per-tick cost is now flat: 10 nodes take 0.01–0.04 ms per tick at ticks 60/600/6000 (was 18 ms at tick 600), and 1000 nodes 1–3 ms. Live frames come straight from current values. A `RecordedChunk` is appended every 30 ticks. Scrubbing back after 6000 ticks costs 5 ms to catch up, then 0.8 ms per `state_at`. Replay is deterministic, and a game works both as a slide and standalone.
  - **Limit found (fundamental to "compile static"):** static code *after* a live part is authored before the game is played, so absolute moves (`move_to`) computed while authoring see the values from before the game. **Rule adopted:** code that depends on a live outcome is a handler on the live part's end event (`self.on("game:end", outro)`), compiled at that moment. Relative animations still compose correctly.
  - Core needs: `Evaluator.add_entries`/`replace_track`, a record of which signals changed, and a live `FrameState` updated slot by slot.
- Wrote `design.md`, the unified architecture with one set of names across all prototypes, and **ADR-0002 (compile static, react with fragments)**. That replaces greenlet with nothing at all: no suspension anywhere. ARCHITECTURE §13 "Two passes" stays, extended by fragments.
- Started agent F, an integration prototype in `prototypes/live/`. It covers:
  - the phase-0 gate against all example scenes
  - widgets
  - a 3-slide talk (clicks, widget, game)
  - the gap fixes
  - a real render
  - NLE editing, the Player and an Excursion
  - the edit layer
- **F integration, done.** 28 tests pass, 1 skipped.
  - Phase-0 gate: 16 real scenes are identical through `SceneRunner` and `prepare()`.
  - A 3-slide talk (clicks, slider widget, Pong game) is recorded as a Performance and rendered to `prototypes/live/out/talk.mp4`, with an `.otio` export and stills. I looked at the stills: the circle and slider and the paddle and ball are drawn.
  - The Player's Excursion gives pixel-identical frames on resume.
  - Corrections are folded into design.md: FrameState needs versions; RELATIVE curves go last; `set_speed` collapses holds.
- Started agent G on `set_speed` and audio sync, because the NLE must keep working for presentations.
- **G audio sync, done.**
  - Root cause: holds were tiny pieces stretched by `Clip.scales`, and `set_speed` overwrote those scales.
  - Fix: holds are audio marks (events at seconds of the Performance audio), the same model as voice words. `set_speed`, `set_scale`, `move` and audio cuts all keep picture and audio in sync. Folded into design §3.8.
- **H takes, done.** 4 tests pass. Model: `InputTake` and `SceneTakes` in `takes/<Scene>.json`. A Performance is a set of takes. Keyframes are not takes. Two recorded Pong takes give two different Logs, and each replays identically.
- **I cameras, done.** 4 tests pass and the per-camera PNGs look right. Cameras are nodes, `Clip.camera` picks one, a live `cut_to` is a fragment, and each window is an `Output` with its own pipeline. Folded into design §3.9.
- Every map ticket now has a proposed answer pending user review.
- Final report: `/tmp/architecture-review-20261103-final.html` (12 diagrams validated). All work committed in c8800363.
