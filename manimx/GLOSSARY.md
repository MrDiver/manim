# Glossary

## Running manimx

**Local app**: manimx running natively on your machine. It does all the heavy work (rendering, Cycles, recording) and serves its views as web pages. It has no code editor.
_Avoid_: desktop app, server

**Browser app**: manimx running entirely in a web page (Pyodide and WebGPU), with no server: the playground (the editor of the local app, with a Code tab, its project kept in a folder or in the browser) and the Player.
_Avoid_: web version, online app

**View**: any window or panel that shows or drives the runtime (audience view, presenter view, Player, timeline, code editor). A view never knows whether it is running in the local app or the browser app.
_Avoid_: page, client, frontend

**Service**: what an application runs behind the port: it keeps its scenes compiled, takes the views' commands and says what each Output shows and what its state is. The port turns that into pictures or scene changes for each view (ADR-0003).
_Avoid_: server, backend, manager

**Command (page)**: one thing an editor page can be told to do, defined once by the module that owns it (views/commands.js): its label, keys, whether it can run and is checked, and what it does. The toolbar's buttons, the menus and the keys all run it by id. A host replaces how it runs where the hosts differ (the browser app renders the video in the page, the local app in a process). Not the undo history's edits (apps/editor/commands.py), which are what a command may send.

**Store**: where the browser app keeps a project's files: a folder on disk (File System Access API, Chrome and Edge) or the browser's IndexedDB, with a ZIP to bring a project in or take it out (views/stores.js). Python never sees it: it works on files the page copies in and out.
_Avoid_: storage, backend, file system (for these)

**Exporter**: writes what an application made as files for another program or for viewers, from a whole timeline rather than frame by frame: the OTIO session, the player file. A `FrameSink` only gets frames.
_Avoid_: sink (for these), writer

## Presenting

**Presentation**: an ordered list of scenes shown as slides. It is its own kind of scene, whose `construct()` returns the slides.
_Avoid_: deck, slideshow

**Slide**: a scene in its role as one step of a presentation. Any scene can be a slide and can still be used on its own.
_Avoid_: page

**Click**: a point inside a slide where it waits for the presenter to advance. In offline rendering it becomes a short pause of a length you can set.
_Avoid_: build, fragment, breakpoint

**Performance**: the record of one run of a presentation, holding its clicks, back-steps, inputs and audio with their real times. Time in a Performance only moves forward: going back appends a back-step and shows the earlier slide's last state.
_Avoid_: session, recording, take

**Player**: plays a Performance back with its audio, like a video, and lets the viewer pause and interact.
_Avoid_: viewer, replay

**Player file**: a recorded talk as one file (``.mxplayer``) that plays in any browser with WebGPU without Python: every frame's scene changes, the talk's slides and visits, its look and its audio. ``manimx publish`` writes it with the page that plays it.
_Avoid_: export, video, bundle (for the file itself)

**Excursion**: what a viewer does with a scene while the Player is paused. It is thrown away on play, which puts the state back to what the Performance says, and it is never saved.
_Avoid_: branch, sandbox

**Hold**: a point where a scene waits for an event (a click, a word), showing its last picture meanwhile (`wait_for`). Unlike retiming, the scene stops.
_Avoid_: pause, breakpoint

**Retime**: making a point of a scene land on an event (`retime("x")`): the clip's time map speeds up or slows down smoothly so the scene gets there exactly when x happens; it never stops (ADR-0004).
_Avoid_: cue, sync, stretch

**Handler**: code a scene registers to run when an input arrives; what it plays starts at that moment.
_Avoid_: callback, listener

**Fragment**: what one handler run adds to a scene: animations starting at the moment of the input.
_Avoid_: patch, delta

**Live part**: a stretch of a scene driven by input every tick, such as a game; it ends on its own end event.
_Avoid_: game loop, live mode

**InputTake**: the inputs of one live run of a scene, saved so offline rendering can replay it. A scene can have several; you choose one, like a voice take. Keyframes are not takes.
_Avoid_: recording, performance, replay file

**Audio mark**: an event at a second of a recording, such as a click during a talk; moving or cutting the audio moves it.
_Avoid_: marker, timestamp

**Audience view**: the full-screen window that shows the running slide to the audience.
_Avoid_: viewer, output window

**Presenter view**: the presenter's own window, showing the current slide, the next slide, speaker notes and a timer. Slide pictures come from the manimx renderer; notes, timer and controls are an HTML shell around them.
_Avoid_: speaker view, control window

**Speaker notes**: the text shown in the presenter view for a slide, taken from the slide scene's docstring.
_Avoid_: comments, annotations

## Editing by hand

**Scene document**: a scene as data (``scenes/<name>.scene.json``): its nodes, each a manimx class by name with its arguments, its length and the keys set on their fields. It compiles like a scene written in code; it is made and edited in the dope sheet, never by code.
_Avoid_: JSON scene, GUI scene, template

**Edit layer**: the keys an author set by hand for one scene, kept beside the code and never written back to it.
_Avoid_: overrides, patch file

**NodeKey**: the name a hand edit uses for a node so it survives code changes: the node's own name, else its class and position, else `camera`.
_Avoid_: node id, uid

**EditCurve**: hand-set keys on one property of one node. An absolute curve replaces what the code does; a relative curve adds to it.
_Avoid_: track, channel

**Orphan**: a curve whose node or property no longer exists in the scene. It is kept so the author can attach it again.
_Avoid_: broken key, dangling edit

## Voice-over

**Script**: what is said over one scene, written before anything is recorded (`scripts/<Scene>.txt`). A scene has at most one; changing it changes only that scene (ADR-0004).
_Avoid_: narration, voice file

**Segment**: one line of a script file.
_Avoid_: part, paragraph

**Section**: a segment on the timeline: a group placed relative to its scene's clip, moved and resized as one, holding the segment's words. It keeps its id when the text around it changes.
_Avoid_: part, block, chunk

**Script word**: a word as planned from the text: a start and a length, moved by hand; spread evenly when the text changes and no audio words exist.
_Avoid_: fake word, placeholder

**Audio word**: the same word as found in a recording (on request), matched to its script word. A section chooses whether its script words or its audio words count.
_Avoid_: transcript word, Whisper word

**Take**: one recording, kept whole: an audio clip under the sections recorded in it, which move with it.
_Avoid_: part, snippet

**Coupled event**: a scene's event whose time follows a script word (by hand, or automatically by name); its time comes from the word track that counts.
_Avoid_: cue, word event
