"""Clock adapters for SceneRunner (design.md §3.1).

``VirtualClock``: time moves only when the runner is told to advance
(offline, tests, replay, Player forks). ``WallClock``: real seconds since
it was made (present mode, standalone games).
"""

from __future__ import annotations

import time as _time


class VirtualClock:
    def __init__(self, time: float = 0.0) -> None:
        self.time = float(time)

    def now(self) -> float:
        return self.time


class WallClock:
    def __init__(self) -> None:
        self.start = _time.monotonic()

    def now(self) -> float:
        return _time.monotonic() - self.start
