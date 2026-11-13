"""manimx: animations written in Python, rendered on the GPU.

Scenes are written with the classes this module exports (see
GETTING_STARTED.md); README.md maps the packages."""

__version__ = "0.1.0"

# What scene code is written with: the core scene side, userland, and the
# value types nodes take (materials, textures, meshes, stroke styles). Render
# classes (RShape2D, ...) are snapshots, not authoring API: they stay in
# manimx.robjects.
from .animation import *  # noqa: F403
from .animation import __all__ as _animation_all
from .playback import *  # noqa: F403
from .playback import __all__ as _playback_all
from .renderer import RenderConfig
from .robjects import CapStyle, JointType, MeshData, PbrMaterial, SurfaceShader, Texture
from .userland import *  # noqa: F403
from .userland import __all__ as _userland_all


def __getattr__(name: str) -> object:
    """``render_image`` on first use: it needs the native renderer
    (drivers/), which a page (Pyodide) has not; the scene classes do not
    (ADR-0003)."""
    if name == "render_image":
        from .drivers import render_image

        return render_image
    raise AttributeError(f"module 'manimx' has no attribute {name!r}")


__all__ = [
    *_animation_all,
    *_playback_all,
    *_userland_all,
    "CapStyle",
    "JointType",
    "MeshData",
    "PbrMaterial",
    "RenderConfig",
    "Texture",
    "SurfaceShader",
    "__version__",
]  # render_image too, but not in *: it needs the native renderer (see __getattr__)
