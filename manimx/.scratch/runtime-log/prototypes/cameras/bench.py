import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from multicam import add_clip, MultiCamClip, MultiCamScene, MultiCamTimeline
from manimx import Square
from manimx.animation.nodes.camera import Camera
from manimx.animation.timing import Timeline

class Big(MultiCamScene):
    def construct(self):
        sq = [Square(0.1).shift([i % 50 * 0.2 - 5, i // 50 * 0.2 - 4, 0]) for i in range(2000)]
        self.add(*sq)
        self.add_camera(Camera("close", frame_height=3.0))
        self.play(*[s.animate.rotate(1.0) for s in sq], run_time=4)

p = Big().prepare()
for clips in (1, 2, 4):
    for cls in (Timeline, MultiCamTimeline):
        tl = cls()
        for k in range(clips):
            add_clip(tl, MultiCamClip(p, camera="close" if k % 2 else "camera", layer=k))
        tl.frame_at(0.0)
        n = 200; s = time.perf_counter()
        for i in range(n):
            tl.frame_at(i / 50)
        print(f"{clips} clips {cls.__name__}: {(time.perf_counter()-s)/n*1e3:.2f} ms/frame")
