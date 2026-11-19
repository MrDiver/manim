"""The views draw the slides themselves (ticket 05): ``manimx present``
of the lazy lists deck, its audience view opened in headless Chromium.
With WebGPU the page draws the port's scene changes into its canvas;
without, it shows the port's pictures.

Needs the WebAssembly package in manimx/views/pkg (core/README.md)
and playwright-core for Node, named by ``PLAYWRIGHT_CORE``; without them
it is skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manimx.apps.presentation import PAGES, make_service
from manimx.drivers.pictures import JpegPictures
from manimx.port import Port
from manimx.port.websocket import serve

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "manimx" / "views" / "pkg"
SCRIPT = Path(__file__).parent / "browser" / "view.mjs"


@pytest.fixture
def presenting():
    playwright = os.environ.get("PLAYWRIGHT_CORE")
    if not playwright or not Path(playwright).exists():
        pytest.skip("set PLAYWRIGHT_CORE to playwright-core's folder")
    if not (PACKAGE / "_core_bg.wasm").exists() or shutil.which("node") is None:
        pytest.skip("build manimx/views/pkg with wasm-pack (core/README.md); needs node")
    server = serve(Port(make_service("manimx.examples.lazy_lists:LazyLists", width=640), JpegPictures()), PAGES)
    yield playwright, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _view(playwright: str, url: str, webgpu: bool, picture: Path, *keys: str) -> dict:
    done = subprocess.run(
        ["node", str(SCRIPT), playwright, url, "1" if webgpu else "0", "1", "640", "360", "1", str(picture), *keys],
        check=True,
        timeout=180,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def _shows_a_slide(picture: Path) -> bool:
    pixels = np.asarray(Image.open(picture).convert("RGB")).astype(int)
    return pixels.std() > 5  # text on a background, not one colour


@pytest.mark.parametrize("page", ["/", "/presenter"])
def test_with_webgpu_the_audience_and_presenter_views_draw_the_slides_themselves(presenting, tmp_path: Path, page: str) -> None:
    playwright, url = presenting
    result = _view(playwright, f"{url}{page}", True, tmp_path / "drawn.png")
    assert result["draws"] is True and result["errors"] == [], result
    assert result["frames"] > 0 and _shows_a_slide(tmp_path / "drawn.png")


def test_next_back_and_a_reload_keep_drawing(presenting, tmp_path: Path) -> None:
    playwright, url = presenting
    result = _view(playwright, f"{url}/", True, tmp_path / "after.png", "ArrowRight", "ArrowRight", "ArrowLeft", "reload")
    assert result["draws"] is True and result["errors"] == [], result
    assert _shows_a_slide(tmp_path / "after.png")


def test_without_webgpu_and_webgl2_the_audience_view_shows_pictures(presenting, tmp_path: Path) -> None:
    playwright, url = presenting
    result = _view(playwright, f"{url}/", False, tmp_path / "picture.png")
    assert result["draws"] is False and result["errors"] == [], result
    assert _shows_a_slide(tmp_path / "picture.png")
