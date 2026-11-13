"""The playground's Python side (apps/playground.py): code to a Service."""

from __future__ import annotations

import pytest

from manimx.animation.runner import VirtualClock
from manimx.apps.playground import EXAMPLE, playground_class, playground_service
from manimx.port import InProcessAdapter, Next, NoPictures, Port, SceneUpdate
from manimx.port.page import PageHost
from manimx.port.messages import WIRE


def test_the_last_scene_the_code_defines_runs() -> None:
    code = EXAMPLE + "\n\nclass Second(Scene):\n    def construct(self):\n        self.add(Circle())\n"
    assert playground_class(code).__name__ == "Second"
    assert playground_class(EXAMPLE).__name__ == "Hello"


def test_code_without_a_scene_says_what_to_write() -> None:
    with pytest.raises(ValueError, match="defines no Scene"):
        playground_class("x = 1")


def test_errors_in_the_code_come_out_as_python_errors() -> None:
    with pytest.raises(NameError):  # raised by construct(), when the Service prepares the scene
        playground_service("from manimx import *\nclass A(Scene):\n    def construct(self):\n        self.add(Nothing())\n", VirtualClock())


def test_the_example_runs_in_the_page_host_and_takes_a_click() -> None:
    posted: list[str | bytes] = []
    host = PageHost(lambda clock: playground_service(EXAMPLE, clock), posted.append)
    assert host.draws and SceneUpdate.from_bytes(posted[0]).start
    host.advance(3.0)
    host.receive(WIRE.encode(Next()))
    host.advance(4.5)
    assert host.port.service.runner.runner().inputs  # the click reached the slide
    state = WIRE.decode(next(p for p in reversed(posted) if isinstance(p, str) and "Changed" in p)).state
    assert state["current"] == "Hello" and state["slides"] == 1


def test_the_playground_service_is_the_presentations() -> None:
    clock = VirtualClock()
    view = InProcessAdapter(Port(playground_service(EXAMPLE, clock), NoPictures()), draws=True)
    assert [m.output for m in view.received if isinstance(m, SceneUpdate)] == ["audience"]
