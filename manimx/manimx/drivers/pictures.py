"""JPEG pictures for a port's views (port/port.py, ``Pictures``).

    port = Port(service, JpegPictures())

The Local app's picture adapter: each picture is rendered by the core's
renderer (:class:`StillRenderer`) and encoded as JPEG for views that do
not draw themselves (a browser without WebGPU).

Decisions:

* **One pipeline per picture size,** the last few kept: the audience's
  large picture and the presenter's small next-slide picture never
  rebuild each other's pipeline.
* **JPEG straight from the RGBA bytes:** reading them as RGBX skips the
  second image a convert to RGB would make (measured on 2026-11-12:
  2.05 to 1.12 ms per 1280x720 picture, identical bytes).
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from ..renderer.config import RenderConfig
from ..robjects import Frame
from .stills import StillRenderer

QUALITY = 85
"""JPEG quality: no visible blocks on flat colors, about 30 KB at 720p."""


class JpegPictures:
    """Renders a view frame and encodes it as JPEG."""

    def __init__(self, keep: int = 4) -> None:
        self._renderer = StillRenderer(keep=keep)

    def render(self, frame: Frame, config: RenderConfig, effects: tuple) -> bytes:
        return jpeg(self._renderer.render(frame, config, effects))


def jpeg(pixels: np.ndarray) -> bytes:
    """RGBA ``pixels`` as JPEG bytes."""
    buffer = io.BytesIO()
    height, width = pixels.shape[:2]
    Image.frombuffer("RGB", (width, height), np.ascontiguousarray(pixels), "raw", "RGBX", 0, 1).save(buffer, "JPEG", quality=QUALITY)
    return buffer.getvalue()


__all__ = ["JpegPictures", "jpeg"]
