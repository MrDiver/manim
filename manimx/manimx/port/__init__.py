"""The port: how every view reaches an application's Service (ADR-0001, ADR-0003).

Layer 7 of ADR-0003. It knows views, messages and transports; it does
not know what a Service does (presenting, playing, editing) nor how a
picture is made (a :class:`~.port.Pictures` adapter is given to it).

======================  =====================================================
``messages.py``         up- and down-messages and their wire form
``port.py``             :class:`Port`, the :class:`Service` protocol,
                        Update streams, pointer hit-testing,
                        :class:`InProcessAdapter`
``websocket.py``        the Local app's host: pages and a WebSocket per view
``page.py``             the Browser app's host: the port inside the page
======================  =====================================================

The views themselves (HTML and JavaScript) are in manimx/views/.
"""

from .messages import WIRE, Back, Changed, Frame, Input, LogGrown, Next, Pause, Play, Pointer, SceneUpdate, SceneView, Seek, ViewSize, Wire
from .port import Adapter, InProcessAdapter, NoPictures, Pictures, Port, Service, Shown, StreamKey, Widgets

__all__ = [
    "WIRE",
    "Adapter",
    "Back",
    "Changed",
    "Frame",
    "InProcessAdapter",
    "Input",
    "LogGrown",
    "Next",
    "NoPictures",
    "Pause",
    "Pictures",
    "Play",
    "Pointer",
    "Port",
    "SceneUpdate",
    "SceneView",
    "Seek",
    "Service",
    "Shown",
    "StreamKey",
    "ViewSize",
    "Widgets",
    "Wire",
]
