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
from typing import Any

from PIL import Image

from ..animation.nodes.widget import Widget
from ..animation.outputs import Output
from ..animation.performance import Performance
from ..animation.player import Player, presentation_class
from ..animation.presentation import Presentation, speaker_notes
from ..animation.runner import NEXT, Clock, WallClock
from ..drivers.stills import StillRenderer
from ..renderer.config import RenderConfig
from .port import Adapter, Changed, Frame, Input, Next, Pause, Play, Pointer, Seek, UICommand, picture_to_world


class PlayerPort:
    """A :class:`Player` behind the port (see the module docs)."""

    def __init__(
        self,
        performance: Performance,
        presentation: type[Presentation] | None = None,
        clock: Clock | None = None,
        config: RenderConfig | None = None,
    ) -> None:
        self.player = Player(performance, presentation)
        self.clock = clock or WallClock()
        self.config = config or RenderConfig(pixel_width=1280, pixel_height=720)
        self.picture = Output("player", None, pixel_width=self.config.pixel_width, pixel_height=self.config.pixel_height)
        self.playing = False
        self._renderer = StillRenderer(keep=1)
        self._adapters: list[Adapter] = []
        self._lock = threading.RLock()
        self._last = self.clock.now()
        """The clock's now at the last tick."""
        self._grabbed: Widget | None = None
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
            self._adapters.append(adapter)
            adapter.deliver(Frame(self._jpeg()))
            adapter.deliver(Changed(self._state()))

    def detach(self, adapter: Adapter) -> None:
        with self._lock:
            if adapter in self._adapters:
                self._adapters.remove(adapter)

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
        """As presenting: a press grabs the widget under it (none: the next
        click), moves drag it, a release lets go."""
        excursion = self.player.excursion
        assert excursion is not None
        runner = excursion.runner
        x, y = picture_to_world(runner.live_view(), self.picture, message.x, message.y)
        if message.action == "down":
            self._grabbed = next((w for w in runner.widgets().values() if w.hit(x, y)), None)
            if self._grabbed is None:
                excursion.input(NEXT)
                return
        widget = self._grabbed
        if widget is None:
            return
        if message.action == "up":
            self._grabbed = None
        value = widget.pointer(message.action, x, y, runner.value_now(widget))
        if value is not None:
            excursion.input(f"widget:{widget.name}", value)

    def _publish(self) -> None:
        messages = [Frame(self._jpeg()), Changed(self._state())]
        for adapter in list(self._adapters):
            for message in messages:
                adapter.deliver(message)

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
        pixels = self._renderer.render(self.player.frame(), config)
        buffer = io.BytesIO()
        Image.fromarray(pixels, "RGBA").convert("RGB").save(buffer, "JPEG", quality=85)
        return buffer.getvalue()


def main(argv: list[str] | None = None) -> None:
    from .present import _load, serve

    parser = argparse.ArgumentParser(prog="python -m manimx.web.player", description="Watch a recorded talk in the browser.")
    parser.add_argument("performance", help="a .performance file (python -m manimx.web.present DECK --record PATH)")
    parser.add_argument("deck", nargs="?", help="module:Presentation, when the recorded one cannot be imported")
    parser.add_argument("--port", type=int, default=8766, help="the page's port (0: any free one)")
    parser.add_argument("--width", type=int, default=1280, help="picture width in pixels (16:9)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)
    performance = Performance.load(args.performance)
    deck = _load(args.deck) if args.deck else presentation_class(performance)
    config = RenderConfig(pixel_width=args.width, pixel_height=round(args.width * 9 / 16))
    port = PlayerPort(performance, deck, config=config)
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
