"""Playback: what shows when (ADR-0003, layer 3, the drivers).

The model (manimx.animation) compiles a scene once into a PreparedScene;
playback decides what time of it shows:

======================  =====================================================
``timing.py``           the Timeline: clips of scenes and audio, any time at
                        once (rendering, the editor), ``frame_at(t)``
``time_map.py``         monotone maps of a clip's time (speed, slow motion)
``outputs.py``          an Output: one picture made per frame
``runner.py``           SceneRunner: one scene live, forward in ticks, with
                        inputs (handlers, fragments); the clocks
``live.py``             live parts (games) recorded as they run
``presentation.py``     Presentation and PresentationRunner: slides, clicks
``performance.py``      Performance: one run of a presentation, recorded
``player.py``           Player: a Performance played back, Excursions
``visits.py``, ``takes.py``  a slide visit's inputs; InputTakes
======================  =====================================================

Playback depends on the model and the render object tree, never the
other way round.
"""

from .runner import Input, SceneRunner, VirtualClock, WallClock
from .time_map import MonotoneMap
from .timing import NEVER, AudioClip, Clip, InvalidRetime, Ramp, SegmentTiming, Timeline, Track, UnresolvedEvents

__all__ = [
    "NEVER",
    "AudioClip",
    "Clip",
    "Input",
    "InvalidRetime",
    "MonotoneMap",
    "Ramp",
    "SceneRunner",
    "SegmentTiming",
    "Timeline",
    "Track",
    "UnresolvedEvents",
    "VirtualClock",
    "WallClock",
]
