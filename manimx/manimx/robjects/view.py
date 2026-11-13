"""What a frame shows, as plain values: the cameras and the views of
render object trees (``RNode``) a renderer is given (ADR-0003: the seam
between the model and the renderers).

``RCamera`` is the snapshot of an ``animation.Camera`` at one time, as
``RNode`` trees are of nodes; ``ViewState`` is one tree seen through one
camera; a ``Frame`` is the views of one picture. The renderers' settings
(size, lighting, shadows) are ``manimx.renderer.RenderConfig``.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._core import RNode
from .transform import Transform

DEFAULT_FRAME_HEIGHT = 8.0
"""Manim's default frame height in world units."""


@dataclass(frozen=True, slots=True)
class RCamera:
    """A camera placed by a :class:`Transform`, looking along its local ``-z``.

    ``field_of_view=None`` gives Manim's default orthographic camera, which
    shows exactly ``frame_height`` world units vertically. A vertical field of
    view in radians switches to a perspective projection.

    Depth of field: things ``focus_distance`` away along the view axis are
    sharp; ``aperture`` is the blur of something infinitely far, as a
    fraction of the image height (0: everything sharp; see
    depth_of_field.wgsl).
    """

    transform: Transform = field(
        default_factory=lambda: Transform(position=(0.0, 0.0, 11.0))
    )
    frame_height: float = DEFAULT_FRAME_HEIGHT
    field_of_view: float | None = None
    near: float = 0.1
    far: float = 100.0
    focus_distance: float = 11.0
    aperture: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.transform.position)

    def view_matrix(self) -> np.ndarray:
        """World to view space (the inverse of the camera's placement)."""
        return np.linalg.inv(self.transform.matrix())

    def projection_matrix(self, aspect_ratio: float) -> np.ndarray:
        """View to clip space with WebGPU's depth range ``[0, 1]``."""
        near, far = self.near, self.far
        if self.field_of_view is None:
            half_height = self.frame_height / 2
            half_width = half_height * aspect_ratio
            return np.array(
                [
                    [1 / half_width, 0, 0, 0],
                    [0, 1 / half_height, 0, 0],
                    [0, 0, -1 / (far - near), -near / (far - near)],
                    [0, 0, 0, 1],
                ]
            )
        focal = 1 / math.tan(self.field_of_view / 2)
        return np.array(
            [
                [focal / aspect_ratio, 0, 0, 0],
                [0, focal, 0, 0],
                [0, 0, far / (near - far), near * far / (near - far)],
                [0, 0, -1, 0],
            ]
        )



@dataclass(frozen=True, slots=True)
class CameraViewState:
    """What one camera view shows in a frame: the picture of ``camera``,
    drawn on the shape with ``uid`` (a ``CameraView`` node), which is
    ``width`` by ``height`` world units, centered on its local origin."""

    uid: int
    camera: RCamera
    width: float
    height: float

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height


class Backend(enum.Enum):
    """Which renderer draws a scene (``Scene.backend``). The compositor
    puts the views of every backend over each other the same way."""

    WGPU = "wgpu"
    """The core's renderer on the GPU: everything manimx draws, fast."""
    CYCLES = "cycles"
    """Blender's path tracer, run in a Blender process: 3D meshes and
    lights only, slow, with global illumination (manimx/backends/cycles/)."""


@dataclass(frozen=True, slots=True)
class ViewState:
    """One scene at one time together with the camera looking at it: what
    a timeline's or prepared scene's ``frame_at`` returns per active clip.
    A renderer draws ``root`` with a ``RenderConfig`` whose ``camera`` and
    ``camera_views`` are this view's. With motion blur, every sub-frame
    gets the camera of its own time, so camera moves blur too.
    """

    root: RNode
    """The render object tree at the time."""
    camera: RCamera
    camera_views: tuple[CameraViewState, ...] = ()
    """The camera views in the tree, rendered before it (see
    :class:`CameraViewState`)."""
    backend: Backend = Backend.WGPU
    """The renderer that draws it (its scene's ``backend``)."""


Frame = ViewState | Sequence[ViewState]
"""What a frame shows: one view, or several drawn over each other in
order (the active clips of a timeline, lowest layer first)."""
