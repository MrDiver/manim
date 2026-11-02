# Brief for prototype agents: live manimx without greenlet

Read first:
- `manimx/GLOSSARY.md`
- `manimx/docs/adr/0001-hexagonal-runtime-two-hosts.md`
- `manimx/.scratch/runtime-log/map.md`
- `manimx/ARCHITECTURE.md` §1, §4.3, §5, §13
- `manimx/manimx/animation/scene.py` (Scene, SceneCompiler, Segment, PreparedScene)
- `manimx/manimx/animation/timing.py` (Timeline, Clip, `live`, `fire`)

## The use cases to cover

All of them, none dropped:

1. **Offline video, as today.** `construct()` runs once, `Timeline`/`Clip`/`MonotoneMap` retiming works, voice takes and cues work, Kdenlive export works. NLE retiming must keep working for presentations, and presentation features must keep working in the NLE.
2. **Presentation.** A Presentation is a scene that returns its slides. Clicks inside a slide come from `next_click(offline=1.0)`. The presenter view and audience view are both separate windows. Back means time only moves forward: a back-step is appended and the previous slide's last state is shown. A Performance records clicks, back-steps, inputs and raw audio with their real times. It exports to video, Kdenlive and the transcript.
3. **Widgets.** Sliders and buttons change scene signals, continuously (through `DerivedSignal`) or discretely (handlers that start animations at "now").
4. **Games**, both as a slide and standalone: an open-ended loop driven by inputs (keys, mouse) with per-tick logic.
5. **Player.** Plays a Performance back with audio. On pause, an Excursion lets the viewer interact, and play throws the Excursion away.
6. **Browser app** (Pyodide). Greenlet does not exist there; only `pyodide.ffi.run_sync` (JSPI) can pause, and only on JS promises. So the design must NOT need to suspend `construct()`.
7. **The editor later:** dope sheet, curve editor and camera paths as a hand-edited keyframe layer over code, never written back to Python.

## The candidate design to test (no greenlet, no yield, no threads)

"**Compile static, react with fragments**":

- `construct()` stays plain and runs to its end once, exactly as today. `wait_for(event)` and `next_click()` do not suspend; they close a Segment that holds until the event fires. This already exists: `Timeline.live` and `Timeline.fire`.
- Live reactions are **handlers** registered in `construct()`, for example `self.on("key:space", fn)` or `self.on(slider, fn)`. When an input arrives at time `now`, the runtime runs `fn` with a compiler whose cursor is at `now`. `fn` uses the normal authoring API (`play`, `wait`, `add`, ...), and what it places becomes a **fragment** appended to the scene's Log (the PreparedScene that grows).
- Games use a **per-tick handler** (for example `self.every_tick(fn, dt)`, or a live `Simulation`) run on a fixed tick grid. Inputs are stamped onto tick indices, so replaying the same input list on a virtual clock rebuilds the identical Log, which makes the whole thing deterministic.
- Behind "now" the Log is pure data, so `state_at(t)`, scrubbing, `Timeline` retiming and rendering all stay as they are.

The open question this design must answer: how does a fragment interact with static placements that come later on the same signal? Make a choice and document it.

## Rules (from the user's memory)

- Names come from the existing Python code. Never invent names silently; list every new name you introduce.
- Nodes store `parent_uid`, never parent object references. Never rely on `id()`, addresses, or the garbage collector for identity.
- Plain readable code.
- Run Python with the repo root virtualenv: `/home/tristan/repositories/manim/.venv/bin/python`.
- Any GPU use needs `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` (check the path exists). Never kill llama-server.
- Do NOT modify files under `manimx/manimx/`, `manimx/core/` or `manimx/tests/` in the main checkout, and do not commit there. Prototype code lives only in your own folder under `manimx/.scratch/runtime-log/prototypes/<name>/`. Import manimx from the main checkout, and subclass or monkey-wrap in your own folder.
- No git commands that change branches, stash, or reset. You may only add files in your own folder.
- End with a `FINDINGS.md` in your folder covering what works, what broke, measured numbers, and the recommended API. Report back in at most 200 words.
