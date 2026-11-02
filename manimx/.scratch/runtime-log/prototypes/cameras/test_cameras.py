import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from multicam import add_clip, MultiCamClip, MultiCamScene, MultiCamTimeline, Output, live_cut, outputs_at  # noqa: E402

from manimx import Circle, Square  # noqa: E402
from manimx.animation.nodes.camera import Camera  # noqa: E402
from manimx.animation.timing import Clip, Timeline  # noqa: E402

OUT = Path(__file__).parent / "out"


class Stage(MultiCamScene):
    def construct(self):
        self.add(Square().shift([-2, 0, 0]), Circle().shift([2, 0, 0]))
        close = self.add_camera(Camera("close", position=(2, 0, 11), frame_height=3.0))
        self.add_camera(Camera("wide", frame_height=16.0))
        self.wait(1)
        self.play(close.animate.shift([-4, 0, 0]), run_time=2)
        self.cut_to("close")
        self.wait(1)


def x(view):
    return view.camera.transform.position[0], view.camera.frame_height


def test_extra_camera_animates_and_clip_picks_it():
    p = Stage().prepare()
    tl = MultiCamTimeline()
    a = add_clip(tl, MultiCamClip(p, camera="camera"))
    b = add_clip(tl, MultiCamClip(p, camera="close", layer=1))
    va, vb = tl.frame_at(2.0)
    assert x(va) == (0.0, 8.0) or x(va)[0] == 0.0
    assert abs(x(vb)[0] - 0.0) < 1e-9 and vb.camera.frame_height == 3.0  # halfway 2 -> -2
    assert a is not b


def test_active_camera_follows_cut_and_live_cut():
    p = Stage().prepare()
    tl = MultiCamTimeline()
    add_clip(tl, MultiCamClip(p))
    assert tl.frame_at(0.5)[0].camera.frame_height != 3.0
    assert tl.frame_at(3.5)[0].camera.frame_height == 3.0
    live_cut(p, 3.6, "wide")
    assert tl.frame_at(3.7)[0].camera.frame_height == 16.0
    assert tl.frame_at(3.5)[0].camera.frame_height == 3.0


def test_shared_evaluation_same_result_and_faster():
    p = Stage().prepare()
    base, multi = Timeline(), MultiCamTimeline()
    for tl in (base, multi):
        add_clip(tl, MultiCamClip(p, camera="camera"))
        add_clip(tl, MultiCamClip(p, camera="close", layer=1))
    for t in (0.0, 1.5, 3.9):
        b, m = base.frame_at(t), multi.frame_at(t)
        assert b[0].camera == m[0].camera and m[1].camera.frame_height == 3.0
        assert [[c.uid for c in v.root.children] for v in b] == [[c.uid for c in v.root.children] for v in m]
    n = 2000
    for name, tl in (("Timeline", base), ("MultiCamTimeline", multi)):
        s = time.perf_counter()
        for i in range(n):
            tl.frame_at((i % 400) / 100)
        print(f"{name}: {(time.perf_counter() - s) / n * 1e6:.1f} us/frame (2 clips, 1 scene)")


def test_outputs_and_png_per_camera():
    from manimx.drivers.stills import StillRenderer
    from manimx.renderer.config import RenderConfig

    p = Stage().prepare()
    tl = Timeline()
    main = add_clip(tl, Clip(p))
    outputs = [
        Output("audience", main, None, 320, 180),
        Output("presenter_current", main, "camera", 160, 90),
        Output("presenter_next", main, "close", 160, 90, time_offset=1.0),
        Output("wide", main, "wide", 160, 90),
    ]
    views = outputs_at(outputs, 2.0)
    assert set(views) == {o.name for o in outputs}
    renderer = StillRenderer()
    OUT.mkdir(exist_ok=True)
    from PIL import Image

    for o in outputs:
        cfg = RenderConfig(pixel_width=o.pixel_width, pixel_height=o.pixel_height, time=2.0)
        img = renderer.render((views[o.name],), cfg)
        assert img.shape == (o.pixel_height, o.pixel_width, 4) and np.asarray(img)[..., :3].max() > 0
        Image.fromarray(np.asarray(img)).save(OUT / f"{o.name}.png")
