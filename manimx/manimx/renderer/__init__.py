"""How a frame is configured: what a renderer is given next to the
render object tree (manimx.robjects).

:class:`RenderConfig` (size, lighting, shadows; the point of view is the
view's ``RCamera``, manimx.robjects) and the effect settings of the core's renderer
(``manimx._core.RenderPipeline``, core/src/render/, its shaders in
core/shaders/), which :mod:`manimx.drivers` drives. See README.md.
"""

from .config import RenderConfig, ShadowMethod
from .effects import Bloom, Effect, RenderSamples, ShaderEffect, ToneMap, ToneMapOperator

__all__ = [
    "Bloom",
    "Effect",
    "RenderConfig",
    "ShadowMethod",
    "RenderSamples",
    "ShaderEffect",
    "ToneMap",
    "ToneMapOperator",
]
