"""The renderer in the browser (ticket 04): the test page (core/web/test.html)
draws a recorded stream of the port's SceneUpdates into a canvas in
headless Chromium on WebGPU, and its picture matches the native one: the
lazy lists deck, a scene with the project's effects (bloom, a tone map)
and a frame of two views drawn over each other.

The fixtures live in tests/browser/: each stream (``<case>.wire``: the
effects, ``encode_effects``, then the SceneUpdates of a
``SceneStream``) and the native pictures of its last tick.
``pytest --update-references`` records them again.

The test needs the WebAssembly build in manimx/views/pkg (``wasm-pack build``,
see core/README.md) and playwright-core for Node, named by the
``PLAYWRIGHT_CORE`` environment variable; without them it is skipped.
"""

from __future__ import annotations

import dataclasses
import functools
import http.server
import os
import shutil
import struct
import subprocess
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manimx.playback.presentation import PresentationRunner
from manimx.playback.runner import VirtualClock
from manimx.drivers.stills import StillRenderer
from manimx.examples.animated_logo import AnimatedLogo
from manimx.examples.bouncing import Bouncing
from manimx.examples.lazy_lists import LazyLists
from manimx.renderer.config import RenderConfig
from manimx.robjects import Frame
from manimx.port.port import SceneStream, StreamKey
from manimx.renderer.effects import Bloom, Effect, ToneMap, ToneMapOperator, encode_effects
from manimx.animation import Scene
from manimx.animation.nodes.light import DirectionalLight
from manimx.userland import Box, Sphere
from test_rendering import EveryNode


class TintedShadow(Scene):
    """A translucent sphere and an opaque box over a floor, lit at an angle:
    the sphere tints the light (translucent shadow casters), which the
    WebGL2 renderer draws in passes of their own (WebGL2 blends every
    target of a pass alike)."""

    def construct(self) -> None:
        self.camera.move_to((0.0, -8.0, 5.0)).look_at((0.0, 0.0, 0.0))
        floor = Box(10.0, 8.0, 0.2, color="#ffffff", roughness=1.0).move_to((0.0, 0.0, -0.1))
        glass = Sphere(0.9, color="#3fa7ff", opacity=0.5).move_to((-1.2, 0.0, 1.2))
        block = Box(1.0, 1.0, 1.0, color="#e07a5f").move_to((1.5, 0.0, 0.8))
        sun = DirectionalLight(direction=(0.4, 0.3, -1.0), intensity=3.0)
        self.add(floor, glass, block, sun)
        self.play(glass.animate.shift((0.5, 0.0, 0.0)), run_time=0.5)

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "browser"
PACKAGE = ROOT / "manimx" / "views" / "pkg"
CSS_SIZE = (640, 360)
TICKS = 300
"""Ticks at 60 per second of the lazy lists deck: the title is written,
then a click at ``CLICK`` goes on to the next slide, still moving at the
last tick."""
CLICK = 240


def _lazy_lists() -> Iterator[Frame]:
    runner = PresentationRunner(LazyLists, VirtualClock())
    for tick in range(1, TICKS + 1):
        if tick == CLICK:
            runner.next()
        runner.advance(tick / 60)
        yield runner.live_view()


def _prepared(*scenes: type, ticks: int = 60) -> Callable[[], Iterator[Frame]]:
    """The first ``ticks`` ticks of ``scenes``, each a view of the frame,
    lowest first."""

    def frames() -> Iterator[Frame]:
        prepared = [scene().prepare() for scene in scenes]
        for tick in range(1, ticks + 1):
            yield tuple(view for scene in prepared for view in scene.frame_at(tick / 60))

    return frames


@dataclasses.dataclass(frozen=True)
class Case:
    frames: Callable[[], Iterator[Frame]]
    effects: tuple[Effect, ...] = ()
    sizes: dict[float, tuple[int, int]] = dataclasses.field(default_factory=lambda: {1.0: CSS_SIZE})
    """Device pixel ratio: the canvas's size in device pixels."""


CASES = {
    "lazy_lists": Case(_lazy_lists, sizes={1.0: (640, 360), 2.5: (1600, 900)}),
    # Bloom works on the lit layer: a scene of lit 3D nodes.
    "bloom": Case(_prepared(EveryNode, ticks=72), effects=(Bloom(intensity=0.5), ToneMap(ToneMapOperator.ACES))),
    "two_views": Case(_prepared(Bouncing, AnimatedLogo)),
    "tinted_shadow": Case(_prepared(TintedShadow, ticks=30)),
}


def _config(width: int, height: int, time: float) -> RenderConfig:
    return dataclasses.replace(RenderConfig(pixel_width=width, pixel_height=height), time=time)


def _record(name: str, case: Case) -> None:
    """The stream as the port sends it (a ``SceneStream``), after the
    effects; and the native pictures of the last tick."""
    FIXTURES.mkdir(exist_ok=True)
    stream = SceneStream()
    messages = [encode_effects(case.effects)]
    for tick, frame in enumerate(case.frames(), start=1):
        messages.append(stream.update("audience", StreamKey(0, None), frame, _config(*CSS_SIZE, tick / 60)).to_bytes())
    (FIXTURES / f"{name}.wire").write_bytes(b"".join(struct.pack("<I", len(message)) + message for message in messages))
    for size in case.sizes.values():
        pixels = StillRenderer(keep=1).render(frame, _config(*size, tick / 60), case.effects)
        Image.fromarray(pixels).save(FIXTURES / f"{name}_{size[0]}x{size[1]}.png")


def _serve(root: Path) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm"}

    def log_message(self, *args) -> None:
        pass


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("renderer", ["auto", "webgl2"])
def test_the_page_draws_the_recorded_stream_like_the_native_renderer(name: str, renderer: str, update_references: bool, tmp_path: Path) -> None:
    case = CASES[name]
    if update_references:
        _record(name, case)
    playwright = os.environ.get("PLAYWRIGHT_CORE")
    if not playwright or not Path(playwright).exists():
        pytest.skip("set PLAYWRIGHT_CORE to playwright-core's folder")
    if not (PACKAGE / "_core_bg.wasm").exists() or shutil.which("node") is None:
        pytest.skip("build manimx/views/pkg with wasm-pack (core/README.md); needs node")
    background = ",".join(str(value) for value in RenderConfig().background_rgba)
    server = _serve(ROOT)
    try:
        for ratio, size in case.sizes.items():
            url = f"http://127.0.0.1:{server.server_port}/core/web/test.html?stream=/tests/browser/{name}.wire&background={background}&samples={RenderConfig().msaa_samples}&renderer={renderer}"
            picture = tmp_path / f"browser_{size[0]}x{size[1]}.png"
            subprocess.run(
                ["node", str(FIXTURES / "screenshot.mjs"), playwright, url, str(ratio), str(CSS_SIZE[0]), str(CSS_SIZE[1]), str(picture)],
                check=True,
                timeout=180,
            )
            browser = np.asarray(Image.open(picture).convert("RGBA")).astype(int)
            native = np.asarray(Image.open(FIXTURES / f"{name}_{size[0]}x{size[1]}.png").convert("RGBA")).astype(int)
            # Drawn at the canvas's device pixels: as large as the native picture.
            assert browser.shape == native.shape, (browser.shape, native.shape)
            difference = np.abs(browser - native).max(axis=2)
            # Within antialiasing: a few edge pixels may differ, nothing else.
            # The WebGL2 renderer draws one sample per pixel (WebGL2 reads no
            # single samples of a multisampled texture), so its edges differ more.
            mean, edges = (1.0, 0.005) if renderer == "auto" else (2.0, 0.02)
            assert difference.mean() < mean, difference.mean()
            assert (difference > 32).mean() < edges, (difference > 32).mean()
    finally:
        server.shutdown()
