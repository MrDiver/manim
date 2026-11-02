"""Prototype: several cameras per scene, a camera per Clip, several outputs.

New names (all prototype, none in manimx yet):
  MultiCamScene.add_camera(camera)  register an extra ``Camera`` node
  MultiCamScene.cut_to(camera)      record a cut on ``active_camera``
  active_camera                     DISCRETE RootSignal: index into ``cameras``
  PreparedScene.cameras             the scene's cameras, ``cameras[0]`` = ``Scene.camera``
  MultiCamClip.camera               the camera name the clip shows (None: follow ``active_camera``)
  MultiCamTimeline                  ``frame_at`` evaluating each (scene, time) once
  Output / outputs_at               several views (clip, camera, size, time offset) from one evaluation
  live_cut(prepared, t, camera)     a cut appended at ``t`` like a live fragment
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from manimx.animation import plan as plan_module
from manimx.animation.animations import SetValue, SignalChange
from manimx.animation.nodes.camera import Camera
from manimx.animation.nodes.camera_view import camera_views
from manimx.animation.scene import PreparedScene, Scene
from manimx.animation.signals.kinds import DISCRETE
from manimx.animation.signals.signal import RootSignal
from manimx.animation.signals.signal_tracks import Change, Placement, SignalTrack, linear
from manimx.animation.timing import Clip, Timeline
from manimx.renderer.config import ViewState
from manimx.robjects import RGroup

# -- cameras as nodes -------------------------------------------------------


class MultiCamScene(Scene):
    def __init__(self) -> None:
        super().__init__()
        self.cameras: list[Camera] = [self.camera]
        self.active_camera = RootSignal(0, DISCRETE, name="active_camera")

    def add_camera(self, camera: Camera) -> Camera:
        """Make ``camera`` one of the scene's cameras: its changes are
        recorded at their time like the default camera's (never drawn)."""
        if any(c.name == camera.name for c in self.cameras):
            raise ValueError(f"a camera named {camera.name!r} exists")
        self.cameras.append(camera)
        self._compiler.timeline_signals.update(s.id for s in camera.signals())
        return camera

    def cut_to(self, camera: Camera | str) -> None:
        index = _index(self.cameras, camera)
        self._compiler.timeline_signals.add(self.active_camera.id)
        self._compiler.record_instant(self.active_camera, Change.ABSOLUTE, index)

    def _prepare(self) -> PreparedScene:
        prepared = super()._prepare()
        prepared.cameras = list(self.cameras)
        prepared.active_camera = self.active_camera
        return prepared


def _index(cameras: list[Camera], camera: Camera | str) -> int:
    name = camera if isinstance(camera, str) else camera.name
    for i, c in enumerate(cameras):
        if c.name == name:
            return i
    raise KeyError(name)


# Core change 1: the plan reads every camera's signals (today only
# scene.camera and CameraView cameras).
_original_readable = plan_module._readable_signals


def _readable_signals(scene):
    signals = _original_readable(scene)
    for camera in getattr(scene, "cameras", ())[1:]:
        signals += camera.signals()
    if hasattr(scene, "active_camera"):
        signals.append(scene.active_camera)
    return signals


plan_module._readable_signals = _readable_signals


def camera_of(prepared: PreparedScene, name: str | None, value) -> Camera:
    """The camera named ``name``, or the one ``active_camera`` holds."""
    cameras = getattr(prepared, "cameras", [prepared.camera])
    if name is None:
        if not hasattr(prepared, "active_camera"):
            return prepared.camera
        return cameras[int(value(prepared.active_camera))]
    return cameras[_index(cameras, name)]


def view_from_evaluated(prepared: PreparedScene, root, camera_name: str | None) -> ViewState:
    """A ViewState from the plan's last evaluation (ScenePlan.frame_at with a chosen camera)."""
    plan = prepared.plan
    value = lambda signal: plan.evaluator.value(plan.slot(signal))  # noqa: E731
    camera = camera_of(prepared, camera_name, value)
    return ViewState(root, camera.render_camera(value), camera_views(plan._camera_views, value), prepared.backend)


# -- a camera per clip ------------------------------------------------------


@dataclass(eq=False)
class MultiCamClip(Clip):
    camera: str | None = None
    """The camera the clip shows, by name (None: the scene's ``active_camera``)."""


class MultiCamTimeline(Timeline):
    def frame_at(self, t: float) -> tuple[ViewState, ...]:
        """Like Timeline.frame_at, but clips of one scene at one compiled
        time share one evaluation and one snapshot (their trees differ
        only in the group uid)."""
        self._ensure_resolved()
        shared: dict[tuple[int, float], object] = {}
        views = []
        for clip in sorted(self.clips, key=lambda clip: clip.layer):
            if self.scene_tracks.get(clip.layer, _default_track()).hidden:
                continue
            compiled = clip.compiled_time(t)
            if compiled is None:
                continue
            key = (clip.scene.uid, compiled)
            root = shared.get(key)
            if root is None:
                root = shared[key] = clip.scene.plan.state_at(compiled, global_time=t, uid=clip.uid)
                # consecutive: the evaluator still holds this time
            elif _last_key[0] != key:
                clip.scene.plan.evaluate(compiled, t)
            _last_key[0] = key
            root = RGroup(root.transform, alpha=root.alpha, uid=clip.uid, children=root.children)
            views.append(view_from_evaluated(clip.scene, root, getattr(clip, "camera", None)))
        return tuple(views)


_last_key: list = [None]


def _default_track():
    from manimx.animation import timing

    return timing._DEFAULT_TRACK


# -- several outputs --------------------------------------------------------


@dataclass
class Output:
    """One picture made per frame: ``clip`` (or its scene) through ``camera``
    at ``pixel_width`` x ``pixel_height``, ``time_offset`` seconds later than the frame
    (the presenter's "next slide" is a later time of the same scene)."""

    name: str
    clip: Clip
    camera: str | None = None
    pixel_width: int = 640
    pixel_height: int = 360
    time_offset: float = 0.0


def outputs_at(outputs: list[Output], t: float) -> dict[str, ViewState]:
    """One ViewState per output; each (scene, compiled time) evaluated and snapshot once."""
    cache: dict[tuple[int, float], object] = {}
    result = {}
    for output in outputs:
        clip = output.clip
        compiled = clip.compiled_time(t + output.time_offset) if clip.timeline else clip.scene.compiled_time_at(t + output.time_offset)
        if compiled is None:
            continue
        key = (clip.scene.uid, compiled)
        if key not in cache:
            cache[key] = clip.scene.plan.state_at(compiled, global_time=t, uid=clip.uid)
        else:
            clip.scene.plan.evaluate(compiled, t)
        result[output.name] = view_from_evaluated(clip.scene, cache[key], output.camera)
    return result


# -- live cut ---------------------------------------------------------------


def live_cut(prepared: PreparedScene, t: float, camera: str) -> None:
    """Append a SetValue on ``active_camera`` at compiled time ``t``, as a
    live handler's fragment would (it lands in the Log, so it is recorded
    and replays)."""
    signal = prepared.active_camera
    track = next((tr for tr in prepared.tracks if tr.signal is signal), None)
    if track is None:
        track = SignalTrack(signal)
        prepared.tracks.append(track)
    order = max((p.order for p in prepared.placements), default=0) + 1
    animation = SetValue(SignalChange(signal, Change.ABSOLUTE, _index(prepared.cameras, camera)))
    placement = Placement(animation, t, 0.0, order, linear)
    track.add(placement, Change.ABSOLUTE)
    prepared.placements.append(placement)
    prepared.refresh()


def add_clip(timeline: Timeline, clip: Clip) -> Clip:
    """Timeline.add without its one-clip-per-PreparedScene check (core
    change 2: the plan snapshots right after evaluating, so sharing is safe)."""
    clip.timeline = timeline
    timeline.clips.append(clip)
    timeline._dirty = True
    return clip
