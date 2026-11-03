"""Camera paths: a camera that follows a path node at a keyed progress.

    path = Polyline([...])
    self.add(CameraPath(path, self.camera, name="flight"))
    edits.run(SetKeys("flight", "progress", ((0.0, 0.0), (4.0, 1.0))))

Design decisions:

* **A CameraPath is a Group holding the path node**, so the path is drawn
  and moved like any content and the CameraPath gets a NodeKey (its name)
  in the edit layer.
* **progress is a root signal, keyed like any field**: hand edits are an
  ``EditCurve`` on ``progress`` through ``SetKeys``; code can animate it
  too. It is the proportion of the path's length (0 start, 1 end).
* **The camera follows through a DerivedSignal**: ``camera.follow`` on the
  path's ``point_at(progress)``, the same derivation as
  ``Shape2D.point_at``, so sampling the camera (``prepare()``,
  ``Timeline.frame_at``) needs nothing camera-path specific.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from ..signals.kinds import SCALAR
from ..signals.signal import RootSignal, Signal
from .camera import Camera
from .group import Group

if TYPE_CHECKING:
    from .curve3d import Curve3D
    from .shape2d import Shape2D


class CameraPath(Group):
    """Moves ``camera`` along ``path`` (a Shape2D or Curve3D) at ``progress``."""

    def __init__(self, path: Shape2D | Curve3D, camera: Camera, *, progress: float = 0.0, name: str | None = None, tags: Iterable[str] = ()) -> None:
        super().__init__(path, name=name, tags=tags)
        self.path = path
        self.camera = camera
        self.progress = RootSignal(float(progress), SCALAR, name=f"{self.name}.progress")
        camera.follow(path.point_at(self.progress))

    def signals(self) -> Iterator[Signal]:
        yield from super().signals()
        yield self.progress

    def edit_fields(self) -> Iterator[tuple[str, Signal]]:
        yield from super().edit_fields()
        yield "progress", self.progress
