"""The manimx side of the Cycles backend: :class:`CyclesRenderer` turns a
view into the messages the Blender process (blender_process.py) applies
and renders, and gets back its picture.

Messages are plain Python values (numbers, strings, lists, dicts,
bytes), so the two sides share no class and no numpy version. A frame::

    {"op": "frame", "scene": uid, "changes": [...], "camera": {...},
     "size": (width, height), "samples": n, "denoise": bool,
     "ambient": (r, g, b), "default_lights": bool, "exposure": x}

answered by ``{"pixels": bytes}`` (RGBA half floats, linear and
premultiplied, top row first) or ``{"error": text}``. The changes are
the core's (``manimx._core.Resolver``) with every render object turned
into a dict:

    ("reset" | "append", items, lights)
    ("set_item", index, item)
    ("set_light", index, light)
    ("remove_items", indices)       those items show nothing until set again

An item is an RShape3D (``"mesh"``, ``"material"``) or a path, an
RShape2D or RCurve3D (``"path"``: its cubic Béziers as float32 bytes, or
None when the Blender process has them already, and one fill and one
stroke color, opacity and width). Blender draws a path as curve
objects: the fill a filled 2D curve, the stroke a curve with a round
thickness, both unlit (blender_process.py).
"""

from __future__ import annotations

import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from multiprocessing.connection import Client, Connection
from pathlib import Path
from typing import Any

import numpy as np

from ..._core import Resolver
from ...renderer.config import RenderConfig
from ...robjects import RCurve3D, RDirectionalLight, RNode, RParticles, RPointLight, RShape2D, RShape3D, RSpotLight
from ...utils.color import linear_rgb

STROKE_WIDTH_SCALE = 0.01
"""World units per unit of stroke width (the core's STROKE_WIDTH_SCALE)."""

BLENDER_PROCESS = Path(__file__).with_name("blender_process.py")
STARTUP_SECONDS = 60.0
"""How long Blender may take to start and connect."""


class CyclesRenderer:
    """Renders views with Cycles in a Blender process of its own:
    ``samples`` paths per pixel, denoised by OpenImageDenoise with
    ``denoise``. ``blender`` is the Blender executable (default: the one
    on PATH)."""

    def __init__(self, samples: int = 64, denoise: bool = True, blender: str | None = None) -> None:
        found = blender or shutil.which("blender")
        if found is None:
            raise RuntimeError("the Cycles backend needs Blender: install it, or pass the path to its executable")
        self.blender = found
        self.samples = samples
        self.denoise = denoise
        self._resolver = Resolver()
        self._meshes_sent: set[int] = set()
        """Versions of the meshes the Blender process has (it keeps them)."""
        self._paths_sent: dict[int, int] = {}
        """A hash of the points the Blender process has per path uid (it
        keeps each path's curves)."""
        self._connection: Connection | None = None
        self._log: Path | None = None
        self._lock = threading.Lock()
        """Held while a message is out: a still, or a whole bake."""
        self._arrived = threading.Condition()
        self._baked: dict[tuple[int, float], int] = {}
        """The animation frame of each baked view: (root uid, time) -> frame."""
        self._uses: dict[int, int] = {}
        """How many baked views still show each animation frame."""
        self._pictures: dict[int, bytes] = {}
        """Pictures Blender sent and no view took yet."""
        self._bake_done = False
        self._bake_error: str | None = None

    def render(self, root: RNode, config: RenderConfig) -> bytes:
        """The picture of the tree under ``root`` seen with ``config``: the
        lit layer as RGBA half floats, linear and premultiplied, top row
        first, ``config``'s size. A view that was baked (:meth:`bake`)
        waits for its picture from the animation; any other is rendered as
        a still."""
        baked = self._baked.get((root.uid, config.time))
        if baked is not None:
            return self._baked_picture(root.uid, config.time, baked)
        with self._lock:
            connection = self._connect()
            connection.send({"op": "frame", **self._settings(config), **self._frame(root, config)})
            reply = connection.recv()
        if "error" in reply:
            raise RuntimeError(f"Blender could not render the frame: {reply['error']} (Blender's output: {self._log})")
        return reply["pixels"]

    def bake(self, views: list[tuple[RNode, RenderConfig]], blend: Path | None = None) -> None:
        """Render ``views`` (each a tree and its config, in the order
        :meth:`render` will ask for them, all of one size) as one Blender
        animation, keyframed from their changes. Returns at once: Blender
        renders in the background, and :meth:`render` of a baked view
        waits for its picture. A view showing exactly what the view of the
        same scene before it showed is not rendered again. ``blend``: save
        the keyframed scene there (to open it in Blender)."""
        if not views:
            return
        frames: list[dict[str, Any]] = []
        last: dict[int, tuple[int, dict[str, Any]]] = {}  # scene -> (frame, its settings)
        self._paths_sent.clear()  # baked paths are objects of their own: send every one's points
        for root, config in views:
            frame = self._frame(root, config)
            same = {key: value for key, value in frame.items() if key != "changes"}
            before = last.get(root.uid)
            if before is not None and not frame["changes"] and before[1] == same:
                number = before[0]  # nothing changed: the picture before
            else:
                number = len(frames)
                frames.append(frame)
                last[root.uid] = (number, same)
            self._baked[(root.uid, config.time)] = number
            self._uses[number] = self._uses.get(number, 0) + 1
        self._paths_sent.clear()
        message = {"op": "bake", **self._settings(views[0][1]), "frames": frames, "blend": str(blend) if blend else None}
        self._lock.acquire()
        try:
            connection = self._connect()
            connection.send(message)
        except BaseException:
            self._lock.release()
            raise
        threading.Thread(target=self._receive_bake, args=(connection,), name="cycles bake", daemon=True).start()

    def _receive_bake(self, connection: Connection) -> None:
        """Collect the pictures of a bake as Blender writes them."""
        try:
            while True:
                reply = connection.recv()
                with self._arrived:
                    if "frame" in reply:
                        self._pictures[reply["frame"]] = reply["pixels"]
                    else:
                        if "error" in reply:
                            self._bake_error = f"Blender could not render the animation: {reply['error']} (Blender's output: {self._log})"
                        self._bake_done = True
                    self._arrived.notify_all()
                if "frame" not in reply:
                    return
        except (EOFError, OSError) as error:
            with self._arrived:
                self._bake_error = f"the Blender process stopped: {error} (its output: {self._log})"
                self._bake_done = True
                self._arrived.notify_all()
        finally:
            self._lock.release()

    def _baked_picture(self, uid: int, time: float, number: int) -> bytes:
        with self._arrived:
            while number not in self._pictures:
                if self._bake_error is not None:
                    raise RuntimeError(self._bake_error)
                if self._bake_done:
                    raise RuntimeError(f"Blender's animation ended without frame {number} (its output: {self._log})")
                self._arrived.wait()
            pixels = self._pictures[number]
            del self._baked[(uid, time)]
            self._uses[number] -= 1
            if self._uses[number] == 0:  # no later view repeats it
                del self._pictures[number], self._uses[number]
            if not self._baked:
                self._bake_done, self._bake_error = False, None
            return pixels

    def _settings(self, config: RenderConfig) -> dict[str, Any]:
        return {"size": (config.pixel_width, config.pixel_height), "samples": self.samples, "denoise": self.denoise}

    def _frame(self, root: RNode, config: RenderConfig) -> dict[str, Any]:
        """What Blender needs to show ``root`` with ``config``: the scene's
        changes since the last sync, the camera and the lights' settings."""
        scene, _, changes = self._resolver.sync(root)
        return {
            "scene": scene,
            "changes": [self._change(change) for change in changes],
            "camera": _camera(config),
            "ambient": tuple(channel * config.ambient_intensity for channel in linear_rgb(config.ambient_color)),
            "default_lights": config.default_lights,
            "exposure": config.exposure,
        }

    def _connect(self) -> Connection:
        """The connection to the Blender process, started on first use."""
        if self._connection is not None:
            return self._connection
        folder = Path(tempfile.mkdtemp(prefix="manimx-cycles-"))
        key = secrets.token_bytes(16)
        socket = folder / "socket"
        self._log = folder / "blender.log"
        with self._log.open("w") as log:
            process = subprocess.Popen(
                [self.blender, "--background", "--factory-startup", "--python", str(BLENDER_PROCESS), "--", str(socket), key.hex(), str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        # Blender listens on the socket once it has started.
        started = time.monotonic()
        connection = None
        while connection is None:
            if process.poll() is not None or time.monotonic() - started > STARTUP_SECONDS:
                process.kill()
                raise RuntimeError(f"Blender did not start the Cycles backend (its output: {self._log})")
            try:
                connection = Client(str(socket), family="AF_UNIX", authkey=key)
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.05)
        self._connection = connection
        self._meshes_sent.clear()
        self._paths_sent.clear()
        weakref.finalize(self, _stop, process, connection, folder)
        return connection

    def _change(self, change: tuple) -> tuple:
        kind = change[0]
        if kind in ("reset", "append"):
            items, clips, lights = change[1]
            if clips:
                raise NotImplementedError("clipping groups are not supported by the Cycles backend")
            return (kind, [self._item(*item) for item in items], [_light(*light) for light in lights])
        if kind == "remove":  # only items: masks need clipping groups, lights are never removed
            return ("remove_items", [place[1] for place in change[1]])
        _, place, node, world, alpha = change
        if place[0] == "item":
            return ("set_item", place[1], self._item(node, world, alpha, -1))
        return ("set_light", place[1], _light(node, world, alpha, -1))

    def _item(self, node: RNode, world: tuple, alpha: float, clip: int) -> dict[str, Any]:
        if isinstance(node, (RShape2D, RCurve3D)):
            return self._path(node, world, alpha)
        if isinstance(node, RParticles) or not isinstance(node, RShape3D):
            raise NotImplementedError(f"{type(node).__name__} is not supported by the Cycles backend: it draws meshes, paths and lights")
        material = node.material
        if material.surface_shader is not None or any(texture is not None for texture in material.textures):
            raise NotImplementedError("textures and surface shaders are not supported by the Cycles backend")
        mesh = node.mesh
        data = None
        if mesh.version not in self._meshes_sent:
            data = (
                np.ascontiguousarray(mesh.positions, dtype=np.float32).tobytes(),
                np.ascontiguousarray(mesh.normals, dtype=np.float32).tobytes(),
                np.ascontiguousarray(mesh.indices, dtype=np.uint32).tobytes(),
            )
            self._meshes_sent.add(mesh.version)
        return {
            "uid": node.uid,
            "world": tuple(world),
            "mesh": mesh.version,
            "mesh_data": data,
            "cast_shadows": node.cast_shadows,
            "material": {
                "base_color": tuple(material.base_color_linear),
                "metallic": material.metallic,
                "roughness": material.roughness,
                "emissive": tuple(material.emissive_linear),
                "emissive_strength": material.emissive_strength,
                "alpha": material.opacity * alpha,
            },
        }


    def _path(self, node: RNode, world: tuple, alpha: float) -> dict[str, Any]:
        """An RShape2D or RCurve3D: its cubic Béziers (sent again only when
        they change), and one color, opacity and width each for its fill
        and stroke (the first of a gradient)."""
        points = np.asarray(node.points, dtype=np.float32)
        if points.shape[1] == 2:
            points = np.column_stack([points, np.zeros(len(points), dtype=np.float32)])
        data = points.tobytes()
        key = hash(data)
        sent = self._paths_sent.get(node.uid) == key
        self._paths_sent[node.uid] = key
        fill = None
        if isinstance(node, RShape2D):
            if node.fill.image is not None:
                raise NotImplementedError("filling a shape with an image is not supported by the Cycles backend")
            fill = (linear_rgb(node.fill.color[0]), float(node.fill.opacity[0]) * alpha)
        stroke = node.stroke
        return {
            "uid": node.uid,
            "world": tuple(world),
            "cast_shadows": node.cast_shadows,
            "path": {
                "points": None if sent else data,
                "fill": fill,
                "stroke": (
                    linear_rgb(stroke.color[0]),
                    float(stroke.opacity[0]) * alpha,
                    float(stroke.width[0]) * STROKE_WIDTH_SCALE,
                ),
            },
        }


def _light(node: RNode, world: tuple, alpha: float, clip: int) -> dict[str, Any]:
    if clip != -1:
        raise NotImplementedError("lights inside clipping groups are not supported by the Cycles backend")
    kind = {RDirectionalLight: "directional", RPointLight: "point", RSpotLight: "spot"}[type(node)]
    light: dict[str, Any] = {
        "uid": node.uid,
        "kind": kind,
        "world": tuple(world),
        "color": linear_rgb(node.color),
        "intensity": node.intensity * alpha,
        "size": node.size,
        "cast_shadows": node.cast_shadows,
    }
    if isinstance(node, RSpotLight):
        light["cone"] = (node.inner_cone_angle, node.outer_cone_angle)
    return light


def _camera(config: RenderConfig) -> dict[str, Any]:
    camera = config.camera
    return {
        "matrix": camera.transform.matrix().tolist(),
        "field_of_view": camera.field_of_view,
        "frame_height": camera.frame_height,
        "near": camera.near,
        "far": camera.far,
    }


def _stop(process: subprocess.Popen, connection: Connection, folder: Path) -> None:
    """End the Blender process (it quits when asked or when the connection
    closes) and remove its folder (the socket, the frame, its output)."""
    try:
        connection.send({"op": "quit"})
        connection.close()
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        process.kill()
    shutil.rmtree(folder, ignore_errors=True)
