# manimx

manimx is an animation engine in the spirit of
[Manim](https://www.manim.community/): you write scenes in Python, and
manimx renders them on the GPU, with 2D shapes, lit 3D meshes, shadows,
motion blur and sound. Scenes are put together into a project with a
timeline, rendered to video from the command line, and edited in the
browser, where narration is written, recorded and timed to the scenes.

```python
from manimx.animation import Scene
from manimx.userland import Circle, FadeIn, Square, RIGHT

class Hello(Scene):
    def construct(self) -> None:
        square = Square(2.0, color="#58C4DD", fill_opacity=0.5)
        self.play(FadeIn(square))
        self.play(square.animate.shift(2 * RIGHT))
        self.add(Circle(1.0, color="#FC6255"))
        self.wait()
```

Start with [GETTING_STARTED.md](GETTING_STARTED.md): install, create a
project, write scenes, render.

## How it works, in one paragraph

`Scene.construct()` runs once and records what every animation does to
every property (a *signal*) and when. That record is handed to the
native core (`manimx._core`, written in Rust), which can then set every
signal to its value at any time, in any order, turn the scene at that
time into GPU records, and draw them. Because any time can be asked
for, scrubbing, retiming, cuts, motion blur and rendering on several
processes all come for free.

## Where things are

```text
manimx/            the Python package, in the layers of docs/adr/0003 (each
                   imports only the layers below it)
  animation/       1 the model: what scenes are made of, compiled once
    signals/         the animatable values and how animations change them
    nodes/           the scene nodes: shapes, meshes, lights, groups, cameras
    scene.py         Scene: construct() once into a PreparedScene
    plan.py          a prepared scene handed to the core as data
    edit_layer.py    keys set by hand on a code scene (the dope sheet's)
  userland/        what a user could have written: Circle, FadeIn, graphs,
                   SVG, Typst and Code, tables, matrices and charts,
                   glTF, rate functions, geometry
  sources/         2 scenes as data: scene documents made in the dope sheet
  playback/        3 what time of a scene shows: the Timeline, the runners
                   (live, with inputs), presenting, recordings, the Player
  robjects/        4 what a frame shows: render object trees, RCamera,
                   ViewState (the seam to the renderers), value types
  renderer/        5 the settings a renderer is given (RenderConfig, effects)
  drivers/         5-6 the native renderer driven: videos and stills,
                   JPEG pictures for views; the sound for editing (.otio)
  backends/        5 other renderers: Blender's Cycles, in its own process
  port/            7 how views reach an application: Port, the Service
                   protocol, WebSocket and in-page hosts
  views/           the pages: audience, presenter, Player, dope sheet,
                   editor (with its Code tab); host.js and stores.js (the
                   editor alone in the page); drawing.js; pkg/ (WebAssembly)
  apps/            8 the applications, only put together: editor (manimx
                   ui), presentation, player and player file, dope sheet,
                   playground (the editor as a static site)
  voice/           scripts: what is said, in parts recorded as takes; their
                   words timed (Whisper) as events scenes sync to, subtitles
  project.py       a project: manimx.json, its scenes and timeline
  cli/             the manimx command
core/              the native core in Rust (evaluation, resolve, wire,
                   rendering; cargo features python, renderer, web)
tests/             the tests, and the reference images in tests/references/
scripts/           benchmarks, rendering scripts, build-playground.sh
example-project/   a finished example project
showcase/          a project showing every feature
```

Every package and module starts with a description of what it holds;
every Rust folder's `mod.rs` starts with a table of its modules.

## What to read

1. [GETTING_STARTED.md](GETTING_STARTED.md): using manimx.
2. [ARCHITECTURE.md](ARCHITECTURE.md): how the whole system fits
   together, which class owns what, and why.
3. [core/README.md](core/README.md) and [CORE.md](CORE.md): the Rust
   core, and the renderer: its stages and how a frame is drawn, pass by
   pass, with pictures.
4. [manimx/renderer/README.md](manimx/renderer/README.md): what the
   renderer draws and how to use it.
5. [REFERENCES.md](REFERENCES.md): every algorithm and where it comes from.
6. [PERFORMANCE.md](PERFORMANCE.md): how fast it is and how it got there.
7. [FUTURE_IDEAS.md](FUTURE_IDEAS.md): what is planned, and what was
   built and taken out again.

## Checks

```bash
uv sync
uv run pytest                          # every test; at least 90% branch coverage
uv run pytest --update-references      # write the reference images again (review them!)
uv run ruff check --no-fix             # lint (without --no-fix it changes files)
cd core && cargo clippy                # lint the Rust core
```

`uv run` builds the Rust core again whenever its sources changed.
Rendered frames are compared with the reference PNGs in
`tests/references/`; on a mismatch, `*.actual.png` and `*.diff.png` are
written next to the reference.
