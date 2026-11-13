"""Render settings: the ``RenderConfig`` a renderer is given next to
the render object tree and its views (manimx.robjects: ``RNode``,
``RCamera``, ``ViewState``)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


from ..robjects.view import CameraViewState, RCamera
from ..utils.color import BLACK, WHITE, ManimColor, ParsableManimColor

class ShadowMethod(enum.Enum):
    """How shadows are filtered (``RenderConfig.shadow_method``)."""

    PCSS = "pcss"
    """Soft shadows whose edges widen with the distance to what casts them
    and the light's ``size`` (contact hardening)."""
    PCF = "pcf"
    """A fixed narrow soft edge, much cheaper (previews)."""


@dataclass(frozen=True, slots=True)
class RenderConfig:
    pixel_width: int = 1920
    pixel_height: int = 1080
    background_color: ParsableManimColor = BLACK
    background_opacity: float = 1.0
    camera: RCamera = field(default_factory=RCamera)
    gpu: str = "high-performance"
    """Which GPU renders: ``"high-performance"`` a dedicated one,
    ``"low-power"`` an integrated one (when the dedicated one is busy, or
    to save power); the only one when there is just one."""
    msaa_samples: int = 4
    time: float = 0.0
    """Seconds, exposed to shaders as ``frame.time``."""
    layer_depth_step: float = 2e-7
    """Depth offset between consecutive 2D layers, see ``vector.wgsl``."""
    ambient_color: ParsableManimColor = WHITE
    ambient_intensity: float = 0.15
    """Constant ambient light on meshes, on top of the scene's lights."""
    exposure: float = 1.0
    """Multiplies lit mesh colors before tone mapping."""
    default_lights: bool = True
    """Light meshes with a key light when the scene contains no lights."""
    shadows: bool = True
    """Master switch for all shadows (lights and objects have their own)."""
    shadow_resolution: int = 2048
    """Width and height of every shadow map in texels."""
    shadow_softness: float = 1.0
    """Multiplies every light's ``size``: 0 gives hard shadows everywhere."""
    shadow_samples: int = 16
    """Taps per shadow lookup; more give smoother penumbras."""
    shadow_method: ShadowMethod = ShadowMethod.PCSS
    """How shadows are filtered (:class:`ShadowMethod`; the names "pcss"
    and "pcf" are taken too)."""
    shadow_share: int = 1
    """How many renders a frame averages (``RenderSamples``). Each takes
    ``shadow_samples / shadow_share`` taps (at least four), rotated
    differently per render, so the average still gets them all."""
    shadow_index: int = 0
    """Which of the ``shadow_share`` renders this is: it turns the tap
    pattern (the same in every frame, so unchanged frames stay equal)."""
    jitter: tuple[float, float] = (0.0, 0.0)
    """Moves the picture by this many pixels (right, up), for the renders
    of ``RenderSamples`` to cover each pixel."""
    camera_views: tuple[CameraViewState, ...] = ()
    """The camera views of the frame (see :class:`CameraViewState`): the
    shape with the uid of entry ``i`` shows layer ``i`` of the renderer's
    camera view texture."""
    hide_camera_views: bool = False
    """Leave the shapes of :attr:`camera_views` out: set while a camera
    view itself is rendered, so views never show views."""
    view_aspect: float | None = None
    """The width / height of the picture (default: of the pixels). A camera
    view renders at the frame's pixel size with the aspect of its plane."""

    def __post_init__(self) -> None:
        if not isinstance(self.shadow_method, ShadowMethod):
            object.__setattr__(self, "shadow_method", ShadowMethod(self.shadow_method))

    @property
    def aspect_ratio(self) -> float:
        if self.view_aspect is not None:
            return self.view_aspect
        return self.pixel_width / self.pixel_height

    @property
    def frame_width(self) -> float:
        return self.camera.frame_height * self.aspect_ratio

    @property
    def background_rgba(self) -> tuple[float, float, float, float]:
        r, g, b = ManimColor.parse(self.background_color).to_rgb()
        return (float(r), float(g), float(b), self.background_opacity)

    @property
    def ambient_rgb(self) -> tuple[float, float, float]:
        """The ambient light's color, sRGB as written (the renderer takes it
        to linear light and multiplies the intensity)."""
        r, g, b = ManimColor.parse(self.ambient_color).to_rgb()
        return (float(r), float(g), float(b))
