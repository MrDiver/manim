"""The presentation application: a deck presented live in the browser.

    manimx present Talk --project .
    python -m manimx.apps.presentation manimx.examples.slide_deck:Deck

opens the audience view; ``/presenter`` is the presenter view (current
and next slide, speaker notes, timer) on the same port. Arrow keys,
space, page keys and a click go forward or back; F (or the button)
toggles full screen.

Put together from (ADR-0003): the deck's code (sources), a
:class:`~manimx.animation.presentation.PresentationRunner` on a
:class:`~manimx.animation.runner.WallClock` (drivers), the port with
JPEG pictures for views that do not draw (port, drivers/pictures.py),
the WebSocket host (port/websocket.py), the audience and presenter
views (views/), and, while editing, a reloader that rebuilds the slide
on save.

Decisions:

* **Two Outputs**: ``audience`` (the current slide) and ``next`` (the
  presenter's next slide, as it is entered), each its own size, so the
  small next-slide picture never rebuilds the audience's pipeline.
* **A held slide sends nothing**: the audience picture's revision is the
  slide's shown time (``SceneRunner.shown_time``), which stops while a
  slide waits for a click; a live part changes it every tick.
* **The next slide is built before it is needed**: while the current
  slide holds, the slide after the next one is prepared, so entering the
  next slide (whose runner already shows it as next) costs no
  ``construct()`` in that tick.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import sys
import threading
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..animation.outputs import Output
from ..animation.presentation import Presentation, PresentationRunner, presenter_view
from ..animation.runner import Clock, WallClock
from ..animation.scene import Scene
from ..port.messages import Back, Input, Next
from ..port.port import Port, Shown, StreamKey, Widgets
from ..port.websocket import serve
from ..renderer.config import RenderConfig

if TYPE_CHECKING:
    from ..project import Project

PAGES = {"/": "audience.html", "/audience": "audience.html", "/presenter": "presenter.html"}


class PresentationService:
    """A :class:`PresentationRunner` behind the port (see the module docs)."""

    def __init__(
        self,
        presentation: type[Presentation],
        clock: Clock | None = None,
        config: RenderConfig | None = None,
        audience: Output | None = None,
        next_slide: Output | None = None,
        effects: tuple = (),
    ) -> None:
        self.runner = PresentationRunner(presentation, clock)
        self.config = config or RenderConfig(pixel_width=1280, pixel_height=720)
        self.effects = effects
        """The frame composer's effects (the project's tone map, bloom)."""
        self.error: str | None = None
        """Why the last reload failed (shown in the presenter view), or None."""
        size = {"pixel_width": self.config.pixel_width, "pixel_height": self.config.pixel_height}
        self.audience = audience or Output("audience", None, **size)
        """The current slide's picture."""
        self.next_slide = next_slide or Output("next", None, **size)
        """The presenter's next-slide picture."""
        self._reloads = 0
        """Reloads so far: each starts the drawing views' streams anew."""
        self._held: tuple[int, float] | None = None

    def receive(self, message: Any) -> None:
        if isinstance(message, Next):
            self.runner.next()
        elif isinstance(message, Back):
            self.runner.back()
        elif isinstance(message, Input):
            self.runner.input(message.name, message.value)
        else:
            raise ValueError(f"not a message for presenting: {message!r}")

    def tick(self) -> None:
        runner = self.runner
        runner.advance(max(runner.now, runner.clock.now()))
        shown = self._shown_time()
        if shown is not None and shown == self._held and runner.current + 2 < len(runner.slides):
            runner.runner(runner.current + 2)  # the slide holds: build the one after the next
        self._held = shown

    def shown(self) -> list[Shown]:
        runner = self.runner
        current = Shown(self.audience, StreamKey(len(runner.visits), self._reloads), self._shown_time(), runner.live_view())
        k = runner.current + 1
        if k >= len(runner.slides):
            return [current, Shown(self.next_slide, StreamKey(-1, self._reloads), ("end", self._reloads), None)]
        return [current, Shown(self.next_slide, StreamKey(k, self._reloads), (k, self._reloads), runner.runner(k).live_view())]

    def state(self) -> dict[str, Any]:
        return {**presenter_view(self.runner), "error": self.error}

    def events(self) -> list[dict[str, Any]]:
        return [dataclasses.asdict(event) for event in self.runner.events]

    def widgets(self, output: str) -> Widgets | None:
        if output != self.audience.name:
            return None
        scene = self.runner.runner()
        return Widgets(scene.widgets().values(), scene.value_now)

    def reload(self, presentation: type[Presentation]) -> None:
        """Present ``presentation`` (the deck after an edit) at the same step.
        What its code raises comes out, and the deck shown stays as it was."""
        self.runner.reload(presentation)
        self._reloads += 1
        self.error = None

    def report(self, error: str | None) -> None:
        """Show ``error`` (a failed reload) in the presenter view until a save fixes it."""
        self.error = error

    def _shown_time(self) -> tuple[int, float] | None:
        """The audience picture's revision: None while a live part runs."""
        scene = self.runner.runner()
        return None if scene.live_game is not None else (len(self.runner.visits), scene.shown_time)


def launch_settings(project: Path | None, width: int | None) -> tuple[Project | None, RenderConfig, tuple]:
    """The project in folder ``project`` (None: none), and the picture
    settings of a live view: the project's (as a preview renders them,
    see ``Project.preview_settings``) or the defaults, ``width`` wide
    (default: the project's width, else 1280) and 16:9."""
    from ..project import Project

    found = Project.load(project) if project is not None else None
    config, effects = RenderConfig(pixel_width=1280, pixel_height=720), ()
    if found is not None:
        settings = found.preview_settings()
        config, effects = settings.render_config(), settings.effects_chain()
        if str(found.root) not in sys.path:  # a recorded deck's module:Name is imported from the project
            sys.path.insert(0, str(found.root))
    w = width or config.pixel_width
    return found, dataclasses.replace(config, pixel_width=w, pixel_height=round(w * 9 / 16)), effects


def make_service(target: str, project: Path | None = None, width: int | None = None, clock: Any = None) -> PresentationService:
    """The Service of ``target`` (a project's presentation or scene by name,
    or ``module:Name``) with the project's settings."""
    found, config, effects = launch_settings(project, width)
    return PresentationService(load_presentation(target, found), clock=clock or WallClock(), config=config, effects=effects)


def load_presentation(target: str, project: Project | None = None) -> type[Presentation]:
    """``target`` as a Presentation: a project's presentation or scene by
    name, or ``module:Name`` (imported from the project's folder when
    there is a project). A plain Scene becomes a deck of one slide, so a
    single scene (a game) runs on its own the same way."""
    from ..project import ProjectError

    if ":" not in target and project is not None:
        if target in project.presentations:
            return project.presentation_class(target)
        if target in project.scenes:
            deck: Any = project.scene_class(target)
        else:
            known = ", ".join([*project.presentations, *project.scenes]) or "none"
            raise ProjectError(f"the project has no presentation or scene named {target!r}", hint=f"known: {known}")
    else:
        module, _, name = target.partition(":")
        loaded = project.import_module(module) if project is not None else importlib.import_module(module)
        deck = getattr(loaded, name or "Deck")
    if isinstance(deck, type) and issubclass(deck, Presentation):
        return deck
    if not (isinstance(deck, type) and issubclass(deck, Scene)):
        raise SystemExit(f"{target} is neither a Presentation nor a Scene")
    scene = deck

    class Single(Presentation):
        def construct(self) -> list[Scene]:
            return [scene()]

    Single.__name__ = Single.__qualname__ = scene.__name__
    return Single


def watch(port: Port, root: Path, target: str) -> Any:
    """A reloader (not started) that rebuilds the slide shown at the same
    step whenever a file of the project in ``root`` is saved; a failing
    edit keeps the deck shown and puts the error in the presenter view."""
    from .editor.reload import ProjectReloader, describe

    service = port.service
    assert isinstance(service, PresentationService)

    class PresentationReloader(ProjectReloader):
        def reload(self) -> None:
            from ..project import Project

            try:
                project = Project.load(root)
                project.unload_modules()
                deck = load_presentation(target, project)
                port.update(lambda: service.reload(deck))
            except Exception as error:  # a syntax error, a failing import or construct(): show it, keep the deck
                message = describe(error, root)
                port.update(lambda: service.report(message))

    return PresentationReloader(None, root, lambda project: None)  # type: ignore[arg-type]  # no preview server


def main(argv: list[str] | None = None) -> None:
    from ..drivers.pictures import JpegPictures

    parser = argparse.ArgumentParser(prog="manimx present", description="Present a deck in the browser.")
    parser.add_argument("deck", help="module:Presentation or module:Scene, e.g. manimx.examples.slide_deck:Deck")
    parser.add_argument("--port", type=int, default=8765, help="the page's port (0: any free one)")
    parser.add_argument("--width", type=int, help="picture width in pixels (16:9); default: the project's, else 1280")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--record", metavar="PATH", help="record a Performance (with microphone audio) to PATH")
    parser.add_argument("--project", type=Path, help="the project folder: its settings, and its decks and scenes by name")
    parser.add_argument("--no-reload", action="store_true", help="do not rebuild the slide when a project file is saved")
    args = parser.parse_args(argv)
    service = make_service(args.deck, args.project, args.width)
    port = Port(service, JpegPictures())
    if args.project is not None and not args.no_reload:
        watch(port, args.project, args.deck).start()  # a daemon thread: ends with the process
    recorder = None
    if args.record:
        from ..animation.performance import Microphone, PerformanceRecorder

        recorder = PerformanceRecorder(service.runner, Microphone())
    server = serve(port, PAGES, number=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Presenting at {url}  (Ctrl+C ends)")
    print(f"Your presenter view (notes, next slide, timer): {url}presenter")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
        if recorder is not None:
            recorder.stop().save(args.record)
            print(f"Performance saved to {args.record}")


if __name__ == "__main__":
    main()


__all__ = ["PAGES", "PresentationService", "launch_settings", "load_presentation", "make_service", "watch"]
