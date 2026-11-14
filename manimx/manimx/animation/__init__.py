"""The animation engine (core): signals, scene nodes, animations and
compiled scenes.

This package is the core of the scene side: the node classes with render
counterparts (Shape2D, Curve3D, Shape3D, the lights, Group,
ClippingGroup), the Animation contract, Scene, Timeline and Simulation.
What a project could write on top of it (Circle, FadeIn, rate functions,
the glTF loader, ...) lives in manimx.userland. It produces render state
(manimx.robjects) that any renderer can draw.

See docs/animation_engine_design.md.
"""

from .animations import (
    Animation,
    AnimationBuilder,
    AnimationGroup,
    ChangeSignals,
    LaggedStart,
    SetValue,
    SignalChange,
    Succession,
    Target,
)
from ..robjects import Backend
from .audio import Sound, SoundEvent, mix, write_wav
from .nodes.camera import Camera, look_rotation
from .nodes.camera_path import CameraPath
from .nodes.camera_view import CameraView
from .nodes.clipping_group import ClippingGroup
from .nodes.curve3d import Curve3D
from .nodes.group import Group
from .nodes.light import DirectionalLight, Light, PointLight, SpotLight
from .nodes.node import Node, PositionMixin, RotationMixin, ScalableMixin, animatable
from .nodes.particles import Particles
from .nodes.shape2d import Shape2D
from .nodes.shape3d import Shape3D
from .scene import SEGMENT_GAP, Retime, Emit, PreparedScene, Scene, Segment
from .signals.kinds import (
    ARRAY,
    COLOR,
    COLORS,
    DISCRETE,
    FACTOR,
    PATH,
    ROTATION,
    SCALAR,
    SCALARS,
    SignalKind,
)
from .signals.rates import linear, smooth
from .signals.signal import (
    DerivedSignal,
    RootSignal,
    Signal,
    TimeSignals,
    Vector3Signal,
    derive,
)
from .signals.signal_tracks import Change, Entry, Placement, SignalTrack
from .simulation import Simulation

__all__ = [
    "look_rotation",
    "ARRAY",
    "COLOR",
    "COLORS",
    "DISCRETE",
    "FACTOR",
    "PATH",
    "ROTATION",
    "SCALAR",
    "SCALARS",
    "SEGMENT_GAP",
    "Animation",
    "AnimationBuilder",
    "AnimationGroup",
    "Backend",
    "Camera",
    "CameraPath",
    "CameraView",
    "Change",
    "ChangeSignals",
    "ClippingGroup",
    "Retime",
    "Curve3D",
    "DerivedSignal",
    "DirectionalLight",
    "Emit",
    "Entry",
    "Group",
    "LaggedStart",
    "Light",
    "Node",
    "Particles",
    "Placement",
    "PointLight",
    "PositionMixin",
    "PreparedScene",
    "RootSignal",
    "RotationMixin",
    "ScalableMixin",
    "Scene",
    "Segment",
    "SetValue",
    "Shape2D",
    "Shape3D",
    "Signal",
    "SignalChange",
    "SignalKind",
    "SignalTrack",
    "Simulation",
    "Sound",
    "SoundEvent",
    "SpotLight",
    "Succession",
    "Target",
    "TimeSignals",
    "Vector3Signal",
    "animatable",
    "derive",
    "linear",
    "mix",
    "smooth",
    "write_wav",
]
