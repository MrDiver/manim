Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 02, 07

## Question

What is a take? Three kinds are on the table: an input log, fired timeline events, and keyframes, modelled like the voice Script/Part/Take. Decide how a live session is recorded into a take, how takes are chosen, and how a take plays back.

## Answer

A take is one recording, made in one go, of what a scene can't compute itself. `InputTake(name, inputs[(tick, name, value)], end, tick_rate)` sits next to the voice `Take`, and `SceneTakes` holds a scene's takes plus the chosen one. They are stored in `takes/<Scene>.json`; the choice lives in that file, like `Part.take`. A Performance is a set of takes: one InputTake per slide plus the raw audio Take. Keyframes are NOT takes: they are hand-made with undo and sit on top of the chosen take. `render_take(Scene, take)` replays the take through `SceneRunner(VirtualClock)`, and `record(...)` records one from code. Open: detecting a take that no longer fits edited code; a take cut off while the game still runs. See prototypes/takes/FINDINGS.txt.
