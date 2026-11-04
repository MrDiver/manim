"""The renderer in the browser (ticket 04): the test page (core/web/test.html)
draws a recorded Update stream of the lazy lists deck into a canvas in
headless Chromium on WebGPU, and its picture matches the native one.

The fixtures live in tests/browser/: the stream (``lazy_lists.wire``,
recorded with ``Resolver.encode``) and the native pictures of its last
tick at two sizes. ``pytest --update-references`` records them again.

The test needs the WebAssembly build in manimx/web/static/pkg (``wasm-pack build``,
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
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manimx import _core
from manimx.animation.presentation import PresentationRunner
from manimx.animation.runner import VirtualClock
from manimx.drivers.stills import StillRenderer
from manimx.examples.lazy_lists import LazyLists
from manimx.renderer.config import RenderConfig

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "browser"
STREAM = FIXTURES / "lazy_lists.wire"
PACKAGE = ROOT / "manimx" / "web" / "static" / "pkg"
TICKS = 300
"""Ticks at 60 per second: the title is written, then a click at
``CLICK`` goes on to the next slide, still moving at the last tick."""
CLICK = 240
CSS_SIZE = (640, 360)
SIZES = {1.0: (640, 360), 2.5: (1600, 900)}
"""Device pixel ratio: the canvas's size in device pixels."""


def _config(width: int, height: int, view, time: float) -> RenderConfig:
    base = RenderConfig(pixel_width=width, pixel_height=height)
    return dataclasses.replace(base, camera=view.camera or base.camera, camera_views=view.camera_views, time=time)


def _record() -> None:
    """The stream: per tick, the view (``encode_view``) and the Update
    (``Resolver.encode``), each with its length; and the native pictures
    of the last tick."""
    FIXTURES.mkdir(exist_ok=True)
    runner = PresentationRunner(LazyLists, VirtualClock())
    resolver = _core.Resolver()
    stream = bytearray()
    for tick in range(1, TICKS + 1):
        if tick == CLICK:
            runner.next()
        runner.advance(tick / 60)
        frame = runner.live_view()
        view = frame if not isinstance(frame, tuple) else frame[0]
        for message in (_core.encode_view(_config(*CSS_SIZE, view, tick / 60)), resolver.encode(view.root)):
            stream += struct.pack("<I", len(message)) + message
    STREAM.write_bytes(bytes(stream))
    for size in SIZES.values():
        pixels = StillRenderer(keep=1).render(frame, _config(*size, view, TICKS / 60))
        Image.fromarray(pixels).save(FIXTURES / f"lazy_lists_{size[0]}x{size[1]}.png")


def _serve(root: Path) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm"}

    def log_message(self, *args) -> None:
        pass


def test_the_page_draws_the_recorded_stream_like_the_native_renderer(update_references: bool, tmp_path: Path) -> None:
    if update_references:
        _record()
    playwright = os.environ.get("PLAYWRIGHT_CORE")
    if not playwright or not Path(playwright).exists():
        pytest.skip("set PLAYWRIGHT_CORE to playwright-core's folder")
    if not (PACKAGE / "_core_bg.wasm").exists() or shutil.which("node") is None:
        pytest.skip("build manimx/web/static/pkg with wasm-pack (core/README.md); needs node")
    background = ",".join(str(value) for value in RenderConfig().background_rgba)
    server = _serve(ROOT)
    try:
        for ratio, size in SIZES.items():
            url = f"http://127.0.0.1:{server.server_port}/core/web/test.html?stream=/tests/browser/{STREAM.name}&background={background}&samples={RenderConfig().msaa_samples}"
            picture = tmp_path / f"browser_{size[0]}x{size[1]}.png"
            subprocess.run(
                ["node", str(FIXTURES / "screenshot.mjs"), playwright, url, str(ratio), str(CSS_SIZE[0]), str(CSS_SIZE[1]), str(picture)],
                check=True,
                timeout=180,
            )
            browser = np.asarray(Image.open(picture).convert("RGBA")).astype(int)
            native = np.asarray(Image.open(FIXTURES / f"lazy_lists_{size[0]}x{size[1]}.png").convert("RGBA")).astype(int)
            # Drawn at the canvas's device pixels: as large as the native picture.
            assert browser.shape == native.shape, (browser.shape, native.shape)
            difference = np.abs(browser - native).max(axis=2)
            # Within antialiasing: a few edge pixels may differ, nothing else.
            assert difference.mean() < 1.0, difference.mean()
            assert (difference > 32).mean() < 0.005, (difference > 32).mean()
    finally:
        server.shutdown()
