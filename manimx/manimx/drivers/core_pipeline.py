"""Pipelined frame rendering on the core's renderer.

:class:`CoreFramePipeline` renders frames: views, each a render object
tree (manimx.robjects) and the camera looking at it, as a timeline's or
prepared scene's ``frame_at`` returns them. The core
(``manimx._core.RenderPipeline``) gets each tree with its
``RenderConfig`` and packs, renders, composites and reads back every
frame in Rust, with up to ``in_flight`` frames on the GPU, so the CPU
prepares the next frames while the GPU draws the earlier ones. Python
only asks for the views of each sub-frame and sets their configs.

Frames come back as RGBA, or with ``pixel_format="nv12"`` as the NV12
planes a video encoder takes, converted on the GPU (a third of the bytes
to read back; see :class:`~.sinks.FrameFormat`).

A frame that shows exactly what the frame before showed is not rendered
(the core compares the trees and configs of every view); its future gets
the previous image.

A view of a scene with ``backend = Backend.CYCLES`` is rendered by the
Cycles backend (manimx.backends.cycles) instead, and the core gets its
picture to composite with the other views.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np

from .. import _core
from ..renderer.config import Backend, Frame, RenderConfig, ViewState
from ..renderer.effects import Bloom, Effect, RenderSamples, ShaderEffect, ToneMap
from .sinks import PixelFormat

class CoreFramePipeline:
    """Renders frames of the core with up to ``in_flight`` of them on the GPU."""

    def __init__(
        self,
        effects: tuple[Effect, ...],
        config: RenderConfig,
        in_flight: int = 3,
        profile: bool = False,
        pixel_format: PixelFormat = "rgba",
        page_bytes: int | None = None,
    ) -> None:
        """``page_bytes`` limits a page of the core's vector records (None:
        what the GPU binds at once); tests make it small to draw a scene
        from many pages."""
        self.effects = tuple(effects)
        self.config = config
        self.in_flight = in_flight
        tone_map = next((effect for effect in effects if isinstance(effect, ToneMap)), ToneMap())
        self.core = _core.RenderPipeline(
            config,
            tone_map.operator.value,
            [_effect_tuple(effect) for effect in effects if isinstance(effect, (Bloom, ShaderEffect))],
            in_flight,
            profile,
            pixel_format,
            page_bytes,
        )
        self._samples = next((effect for effect in effects if isinstance(effect, RenderSamples)), RenderSamples(1))
        self._futures: dict[int, Future[np.ndarray]] = {}
        """Futures of the frames on the GPU, by submission number (the
        caller's indices need not be unique)."""
        self._submitted = 0
        self._last: Future[np.ndarray] | None = None
        self._cycles: Any = None

    def submit(self, index: int, time: float, scene: Frame | Callable[[float], Frame]) -> Future[np.ndarray]:
        """Queue the frame at ``time``; the future gets its pixels: an
        ``(H, W, 4)`` uint8 RGBA array, or an NV12 frame.
        """
        sub_frames = self._sub_frames(scene, time)
        future: Future[np.ndarray] = Future()
        future.set_running_or_notify_cancel()
        number = self._submitted
        self._submitted += 1
        held = self.core.render(number, sub_frames)
        if held and self._last is not None:
            # The same picture as the frame before: no render, no readback.
            self._last.add_done_callback(lambda done: _pass_on(done, future))
        else:
            self._futures[number] = future
        self._last = future
        self._deliver(self.core.finished())
        return future

    def render(self, scene: Frame | Callable[[float], Frame], time: float) -> np.ndarray:
        """The frame at ``time``, waiting for it: ``(H, W, 4)`` uint8 RGBA."""
        future = self.submit(0, time, scene)
        self.flush()
        return future.result()

    def flush(self) -> None:
        """Wait for every submitted frame."""
        self._deliver(self.core.finished(wait=True))

    def gpu_timings(self) -> dict[str, float]:
        """GPU milliseconds per pass since the last call (with ``profile``)."""
        return self.core.gpu_timings()

    def _deliver(self, finished: list[tuple[int, np.ndarray]]) -> None:
        for number, image in finished:
            self._futures.pop(number).set_result(image)

    def bake(self, times: list[float], scene: Callable[[float], Frame], blend: Path | None = None) -> None:
        """Before rendering the frames at ``times``: give every view of
        them that Cycles renders to the Cycles backend at once, to be
        keyframed and rendered as one animation (CyclesRenderer.bake); the
        frames then take their pictures from it. ``blend``: save the
        keyframed Blender scene there."""
        views: list[tuple[Any, RenderConfig]] = []
        for time in times:
            for _, sub_frame in self._sub_frame_views(scene, time):
                views += [(view.root, seen) for view, seen in sub_frame if view.backend is Backend.CYCLES]
        if views:
            self._cycles_renderer().bake(views, blend)

    def _sub_frames(self, scene: Frame | Callable[[float], Frame], time: float) -> list[tuple[float, list[tuple]]]:
        """``(weight, views)`` of each render of the frame at ``time``: each
        view as every renderer takes it, the render object tree (a picture
        for a view Cycles renders: the compositor gets it) and the
        ``RenderConfig`` to see it with."""
        return [
            (weight, [(self._cycles_renderer().render(view.root, seen) if view.backend is Backend.CYCLES else view.root, seen) for view, seen in views])
            for weight, views in self._sub_frame_views(scene, time)
        ]

    def _sub_frame_views(self, scene: Frame | Callable[[float], Frame], time: float) -> list[tuple[float, list[tuple[ViewState, RenderConfig]]]]:
        """``(weight, views)`` of each render of the frame at ``time``, each
        view with the ``RenderConfig`` to see it with (the view's camera and
        camera views, the time, the render's share of the shadow taps and
        its camera offset)."""
        samples = self._samples
        moving = callable(scene) and samples.shutter > 0
        times = samples.sample_times(time) if moving else [(time, 1 / samples.count)] * samples.count
        still = None if moving else (scene(time) if callable(scene) else scene)
        result = []
        for index, (t, weight) in enumerate(times):
            frame = scene(t) if still is None else still
            views = [frame] if isinstance(frame, ViewState) else list(frame)
            config = dataclasses.replace(self.config, time=t, shadow_share=samples.count, shadow_index=index, jitter=samples.jitter(index))
            seen = [(view, dataclasses.replace(config, camera=view.camera or self.config.camera, camera_views=view.camera_views)) for view in views]
            result.append((weight, seen))
        return result

    def _cycles_renderer(self) -> Any:
        """The Cycles backend of this pipeline, started on first use."""
        if self._cycles is None:
            from ..backends.cycles import CyclesRenderer

            self._cycles = CyclesRenderer()
        return self._cycles


def encode_effects(effects: tuple[Effect, ...]) -> bytes:
    """``effects`` as a browser renderer is created with them
    (``_core.encode_effects``): the same tone map and image effects as a
    :class:`CoreFramePipeline` of them, so a page draws what it renders."""
    tone_map = next((effect for effect in effects if isinstance(effect, ToneMap)), ToneMap())
    return _core.encode_effects(tone_map.operator.value, [_effect_tuple(effect) for effect in effects if isinstance(effect, (Bloom, ShaderEffect))])


def _effect_tuple(effect: Bloom | ShaderEffect) -> tuple:
    if isinstance(effect, Bloom):
        return ("bloom", effect.threshold, effect.knee, effect.intensity, effect.radius, effect.levels)
    return ("shader", effect.code, effect.stage, list(effect.values))


def _pass_on(done: Future[np.ndarray], future: Future[np.ndarray]) -> None:
    """Complete ``future`` like ``done`` (a held frame repeats its image)."""
    error = done.exception()
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(done.result())


__all__ = ["CoreFramePipeline", "encode_effects"]
