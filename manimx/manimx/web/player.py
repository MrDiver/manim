"""Watching a recorded Performance in the browser: the Player behind the port.

    python -m manimx.web.player talk.performance [module:Presentation]

opens the Player view: the talk plays like a video with its audio; Pause
stops it, and the viewer can then use the slide (its sliders, buttons,
keys, clicks) without changing the recording. Play goes on from the
recording as it was.

:class:`PlayerPort` speaks the same port as :class:`~.port.PresentationPort`
(ADR-0001): up :class:`~.port.Play`, :class:`~.port.Pause`,
:class:`~.port.Seek`, :class:`~.port.Pointer`, :class:`~.port.Input`,
:class:`~.port.Next`; down :class:`~.port.Frame` and :class:`~.port.Changed`.
It is served by :func:`.present.serve`, so the WebSocket and the frame
loop are the presenting ones.

Decisions:

* **The browser plays the audio**, from ``GET /audio.wav`` (the
  Performance's raw audio, as saved). The page keeps the audio element's
  time in step with ``Changed.state["time"]`` and drops it while paused;
  the port's clock decides what picture shows, so a slow page lags its
  sound, never its pictures.
* **While paused, the Excursion's clock runs** on the port's clock, so
  what a handler starts plays out; the Player's time stays still.
* **A press on no widget during an Excursion is the slide's next click**
  (``Input("next")`` to the fork), as presenting does; it never leaves
  the slide, since the Excursion is one slide.
* **Seek (the scrub bar) always shows the recording** and ends any
  Excursion; it keeps playing or paused as it was.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import threading
import webbrowser
from pathlib import Path
from typing import Any

from ..animation.outputs import Output
from ..animation.performance import Performance
from ..animation.player import Player, presentation_class
from ..animation.presentation import Presentation, speaker_notes
from ..animation.runner import NEXT, Clock, WallClock
from ..drivers.stills import StillRenderer
from ..renderer.config import RenderConfig
from .port import Adapter, AttachedView, Changed, SceneUpdate, Frame, Input, Next, Pause, Play, Pointer, PointerDrag, Seek, StreamKey, UICommand, Views, jpeg, picture_to_world


class PlayerPort:
    """A :class:`Player` behind the port (see the module docs)."""

    def __init__(
        self,
        performance: Performance,
        presentation: type[Presentation] | None = None,
        clock: Clock | None = None,
        config: RenderConfig | None = None,
        effects: tuple = (),
    ) -> None:
        self.player = Player(performance, presentation)
        self.clock = clock or WallClock()
        self.config = config or RenderConfig(pixel_width=1280, pixel_height=720)
        self.effects = effects
        self.picture = Output("player", None, pixel_width=self.config.pixel_width, pixel_height=self.config.pixel_height)
        self.playing = False
        self._renderer = StillRenderer(keep=1)
        self._views = Views()
        self._lock = threading.RLock()
        self._last = self.clock.now()
        """The clock's now at the last tick."""
        self._drag = PointerDrag()
        self._excursions = 0
        """Pauses so far: each Excursion is a stream of its own."""
        slides = self.player.presentation().slides()
        self._names = [type(slide).__name__ for slide in slides]
        self._notes = [speaker_notes(slide) for slide in slides]

    def audio_wav(self) -> bytes | None:
        """The Performance's raw audio as a WAV file, None without audio."""
        audio = self.player.performance.audio
        if audio is None:
            return None
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as file:
            file.setnchannels(audio.channels)
            file.setsampwidth(audio.sample_width)
            file.setframerate(audio.sample_rate)
            file.writeframes(audio.data)
        return buffer.getvalue()

    def attach(self, adapter: Adapter) -> None:
        with self._lock:
            self._views.add(adapter, lambda view: [self._scene_update(view) if view.draws else Frame(self._jpeg()), Changed(self._state())])

    def detach(self, adapter: Adapter) -> None:
        with self._lock:
            self._views.remove(adapter)

    def receive(self, message: Any) -> None:
        """An up-message from a view."""
        with self._lock:
            player = self.player
            if isinstance(message, Play):
                player.resume()
                if player.time >= player.duration:
                    player.play_to(0.0)
                self.playing = True
            elif isinstance(message, Pause):
                self.playing = False
                player.pause()
                self._excursions += 1
            elif isinstance(message, Seek):
                player.play_to(float(message.time))
            elif isinstance(message, (Input, Pointer, Next)):
                if player.excursion is None:  # inputs only reach a paused slide
                    return
                if isinstance(message, Input):
                    player.excursion.input(message.name, message.value)
                elif isinstance(message, Next):
                    player.excursion.input(NEXT)
                else:
                    self._pointer(message)
            elif not isinstance(message, UICommand):
                raise ValueError(f"not an up-message for the Player: {message!r}")
            self._last = self.clock.now()
            self._publish()

    def tick(self) -> None:
        """Move the playing time, or the Excursion's clock, by the clock's step."""
        with self._lock:
            now = self.clock.now()
            step, self._last = now - self._last, now
            player = self.player
            if self.playing:
                player.play_to(player.time + step)
                if player.time >= player.duration:
                    self.playing = False
            elif player.excursion is not None and step > 0:
                player.excursion.advance(step)
            else:
                return
            self._publish()

    # -- inside ---------------------------------------------------------------

    def _pointer(self, message: Pointer) -> None:
        """As presenting (:class:`~.port.PointerDrag`); a press on no widget
        is the slide's next click."""
        excursion = self.player.excursion
        assert excursion is not None
        runner = excursion.runner
        x, y = picture_to_world(runner.live_view(), self.picture, message.x, message.y)
        up = self._drag.up_message(message.action, x, y, runner.widgets().values(), runner.value_now)
        if isinstance(up, Next):
            excursion.input(NEXT)
        elif isinstance(up, Input):
            excursion.input(up.name, up.value)

    def _publish(self) -> None:
        picture: list[Frame] = []  # rendered once, for every view that shows pictures
        state = Changed(self._state())

        def messages(view: AttachedView) -> list[Any]:
            if view.draws:
                return [self._scene_update(view), state]
            if not picture:
                picture.append(Frame(self._jpeg()))
            return [picture[0], state]

        self._views.send(messages)

    def _scene_update(self, view: AttachedView) -> SceneUpdate:
        """The next update of ``view``'s stream: one stream per visit shown,
        and one per Excursion (a slide of its own); scrubbing within a
        visit keeps the stream."""
        player = self.player
        key = StreamKey(player.visit_number_at(player.time), self._excursions if player.excursion is not None else None)
        return view.stream(self.picture.name).update(self.picture.name, key, player.frame(), self.config)

    def _state(self) -> dict[str, Any]:
        player = self.player
        slide = player.visit_at(player.time).slide
        return {
            "time": player.time,
            "duration": player.duration,
            "playing": self.playing,
            "exploring": player.excursion is not None,
            "slide": slide + 1,
            "slides": len(self._names),
            "slide_name": self._names[slide],
            "notes": self._notes[slide],
            "visits": [{"start": v.start, "slide": v.slide + 1, "name": self._names[v.slide]} for v in player.performance.visits],
        }

    def _jpeg(self) -> bytes:
        config = dataclasses.replace(self.config, pixel_width=self.picture.pixel_width, pixel_height=self.picture.pixel_height)
        return jpeg(self._renderer.render(self.player.frame(), config, self.effects))


def main(argv: list[str] | None = None) -> None:
    from .present import _load, launch_settings, serve

    parser = argparse.ArgumentParser(prog="python -m manimx.web.player", description="Watch a recorded talk in the browser.")
    parser.add_argument("performance", help="a .performance file (python -m manimx.web.present DECK --record PATH)")
    parser.add_argument("deck", nargs="?", help="module:Presentation, when the recorded one cannot be imported")
    parser.add_argument("--port", type=int, default=8766, help="the page's port (0: any free one)")
    parser.add_argument("--width", type=int, help="picture width in pixels (16:9); default: the project's, else 1280")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--project", type=Path, help="the project folder: its settings, and its decks by name")
    args = parser.parse_args(argv)
    project, config, effects = launch_settings(args.project, args.width)
    performance = Performance.load(args.performance)
    deck = _load(args.deck, project) if args.deck else presentation_class(performance)
    port = PlayerPort(performance, deck, config=config, effects=effects)
    server = serve(port, number=args.port)  # type: ignore[arg-type]  # the same port interface
    url = f"http://127.0.0.1:{server.server_address[1]}/player"
    print(f"Playing at {url}  (Ctrl+C ends)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()


__all__ = ["PlayerPort"]
