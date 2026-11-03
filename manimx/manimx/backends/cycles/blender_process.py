"""The Blender side of the Cycles backend, run by Blender itself::

    blender --background --factory-startup --python blender_process.py -- SOCKET KEY FOLDER

It listens on SOCKET (a Unix socket, authenticated with the hex KEY),
keeps the scenes it is sent as Blender objects, and renders them (the
messages are described in client.py) in one of two ways:

* **a frame:** the changes are applied to the objects and one still is
  rendered (previews, single pictures);
* **a bake:** the changes of every frame of a render are applied one
  frame after another and recorded as keyframes, then Blender renders
  the whole range as one animation and sends each picture back as it is
  written. Cycles keeps its scene between the frames of an animation
  (persistent data), so the GPU is not left waiting while the scene is
  synced again for every frame.

Objects are kept by what they show: a node's uid, and for a baked mesh
or path also its mesh or points version (a mesh swap or a reshaped path
is a different object, shown on its own frames). A reset hides objects
instead of deleting them, so their keyframes survive. An object is
rendered while it is in its scene's current lists and that scene is the
one rendered.

It imports nothing of manimx: it runs in Blender's own Python, with
Blender's numpy and OpenImageIO.

Units: a manimx light's intensity is lux-like, as glTF's
KHR_lights_punctual: a directional light's is the strength of a Blender
sun (a white diffuse surface lit head-on by pi appears white in both),
and a point or spot light of intensity I is a Blender light of 4 pi I
watts, as Blender's glTF importer converts them
(https://docs.blender.org/manual/en/latest/addons/import_export/scene_gltf2.html).
"""

import math
import sys
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from bpy_extras import anim_utils
from mathutils import Matrix, Vector


def matrix(world):
    """A Blender matrix of 16 numbers given column by column."""
    return Matrix([[world[column * 4 + row] for column in range(4)] for row in range(4)])


class Scene:
    """One manimx scene: a collection of its objects, in manimx's order."""

    def __init__(self, uid):
        self.uid = uid
        self.collection = bpy.data.collections.new(f"scene {uid}")
        bpy.context.scene.collection.children.link(self.collection)
        self.items = []
        """The objects shown now, in manimx's order (a path: its fill)."""
        self.lights = []
        self.pool = {}
        """Every object made for this scene, by what it shows."""
        self.strokes = {}
        """The stroke object of each path's fill object, by its name."""

    def clear(self):
        """Nothing shown (the objects are kept, see the module docs)."""
        self.items, self.lights = [], []

    def shown(self):
        """The objects shown now: the items (with their strokes) and lights."""
        shown = set(self.lights)
        for thing in self.items:
            if thing is None:  # removed
                continue
            shown.add(thing)
            if thing.name in self.strokes:
                shown.add(self.strokes[thing.name])
        return shown

    def objects(self):
        for thing in self.pool.values():
            yield thing
            if thing.name in self.strokes:
                yield self.strokes[thing.name]


class Keys:
    """Values recorded per frame while baking, written as keyframes at the
    end: per animated property its ``(frame, value)`` list, a value only
    where it changed. Keys are constant: Blender shows on each frame
    exactly the value manimx sampled for it."""

    def __init__(self):
        self.channels = {}
        """(ID, data path, index) -> [frames, values, last value]."""

    def record(self, owner, path, frame):
        """Record ``owner``'s property ``path`` (all its components) at
        ``frame``."""
        value = owner.path_resolve(path)
        values = list(value) if hasattr(value, "__len__") else [value]
        for index, component in enumerate(values):
            component = float(component)
            key = (owner, path, index if len(values) > 1 else -1)
            channel = self.channels.get(key)
            if channel is None:
                self.channels[key] = [[frame], [component], component]
                if path == "hide_render" and frame > 1:
                    # Made later: hidden until then (a first key holds
                    # backwards too).
                    self.channels[key] = [[1, frame], [1.0, component], component]
            elif channel[2] != component:
                channel[0].append(frame)
                channel[1].append(component)
                channel[2] = component

    def write(self):
        """Put the recorded values into actions, one per animated ID."""
        by_owner = {}
        for (owner, path, index), (frames, values, _) in self.channels.items():
            by_owner.setdefault(owner, []).append((path, index, frames, values))
        for owner, curves in by_owner.items():
            animation = owner.animation_data_create()
            action = bpy.data.actions.new(f"bake {owner.name}")
            slot = action.slots.new(id_type=owner.id_type, name=owner.name)
            animation.action = action
            animation.action_slot = slot
            channels = anim_utils.action_ensure_channelbag_for_slot(action, slot)
            for path, index, frames, values in curves:
                curve = channels.fcurves.new(path, index=max(index, 0))
                curve.keyframe_points.add(len(frames))
                curve.keyframe_points.foreach_set("co", [number for pair in zip(frames, values) for number in pair])
                curve.keyframe_points.foreach_set("interpolation", [0] * len(frames))  # CONSTANT
                curve.update()

    @staticmethod
    def clear():
        """Remove every baked action (a still after a bake sets values)."""
        for thing in list(bpy.data.objects) + list(bpy.data.materials) + list(bpy.data.lights) + list(bpy.data.cameras) + list(bpy.data.curves) + list(bpy.data.worlds):
            for owner in (thing, getattr(thing, "node_tree", None)):
                if owner is not None and owner.animation_data is not None:
                    owner.animation_data_clear()
        for action in list(bpy.data.actions):
            bpy.data.actions.remove(action)


class Renderer:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.scene = bpy.context.scene
        self.meshes = {}
        """Blender meshes by manimx mesh version."""
        self.paths = {}
        """Per path uid: how many times its points were sent (its version)."""
        self.scenes = {}
        self.baking = False
        """While baking, a mesh or points version is an object of its own."""
        self.touched = set()
        """Objects changed since the frame was last recorded (a bake)."""
        self.default_light = None
        self.gpu = self._use_gpu()
        render = self.scene.render
        render.engine = "CYCLES"
        render.film_transparent = True  # the compositor puts the background
        render.resolution_percentage = 100
        render.use_persistent_data = True
        render.image_settings.file_format = "OPEN_EXR"
        render.image_settings.color_mode = "RGBA"
        render.image_settings.color_depth = "32"
        render.filepath = str(self.folder / "frame.exr")
        self.scene.view_settings.view_transform = "Standard"
        self.scene.cycles.denoising_use_gpu = self.gpu
        world = bpy.data.worlds.new("ambient")
        world.use_nodes = True
        self.scene.world = world
        self.background = world.node_tree.nodes["Background"]
        camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        camera.data.sensor_fit = "VERTICAL"
        self.scene.collection.objects.link(camera)
        self.scene.camera = camera
        self.camera = camera

    def _use_gpu(self):
        """Render on the GPU (OptiX, else CUDA, HIP or oneAPI) when there is one."""
        preferences = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                preferences.compute_device_type = kind
            except TypeError:
                continue
            preferences.get_devices()
            devices = [device for device in preferences.devices if device.type == kind]
            if devices:
                for device in preferences.devices:
                    device.use = device.type == kind
                self.scene.cycles.device = "GPU"
                return True
        self.scene.cycles.device = "CPU"
        return False

    # -- the scene -------------------------------------------------------------

    def apply(self, scene, changes):
        for change in changes:
            kind = change[0]
            if kind == "reset":
                scene.clear()
            if kind in ("reset", "append"):
                for item in change[1]:
                    scene.items.append(self._place(scene, item, len(scene.items)))
                scene.lights += [self._light(scene, light) for light in change[2]]
            elif kind == "set_item":
                scene.items[change[1]] = self._place(scene, change[2], change[1])
            elif kind == "set_light":
                scene.lights[change[1]] = self._light(scene, change[2])
            elif kind == "remove_items":
                for index in change[1]:
                    scene.items[index] = None  # an empty place (manimx/core/src/world/)

    def _place(self, scene, item, order):
        """The object showing ``item``, made if there is none, set to it."""
        if "path" in item:
            uid = item["uid"]
            if item["path"]["points"] is not None:
                self.paths[uid] = self.paths.get(uid, 0) + 1
            key = ("path", uid, self.paths[uid] if self.baking else 0)
            thing = scene.pool.get(key) or self._path_object(scene, key)
            self._update_path(scene, thing, item, order)
        else:
            key = ("mesh", item["uid"], item["mesh"] if self.baking else 0)
            thing = scene.pool.get(key) or self._mesh_object(scene, key, item)
            self._update_item(thing, item)
        self.touched.add(thing)
        return thing

    def _mesh(self, version, data):
        if version in self.meshes:
            return self.meshes[version]
        positions, normals, indices = (np.frombuffer(part, dtype) for part, dtype in zip(data, (np.float32, np.float32, np.uint32)))
        triangles = len(indices) // 3
        mesh = bpy.data.meshes.new(f"mesh {version}")
        mesh.vertices.add(len(positions) // 3)
        mesh.vertices.foreach_set("co", positions)
        mesh.loops.add(len(indices))
        mesh.loops.foreach_set("vertex_index", indices.astype(np.int32))
        mesh.polygons.add(triangles)
        mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * triangles, 3, dtype=np.int32))
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.ones(triangles, dtype=bool))
        mesh.normals_split_custom_set_from_vertices(normals.reshape(-1, 3).tolist())
        mesh.materials.append(None)  # a slot for each object's own material
        self.meshes[version] = mesh
        return mesh

    def _mesh_object(self, scene, key, item):
        thing = bpy.data.objects.new(f"item {item['uid']}", self._mesh(item["mesh"], item["mesh_data"]))
        thing.rotation_mode = "QUATERNION"
        scene.collection.objects.link(thing)
        thing.material_slots[0].link = "OBJECT"
        material = bpy.data.materials.new(f"material {item['uid']}")
        material.use_nodes = True
        thing.material_slots[0].material = material
        scene.pool[key] = thing
        return thing

    def _update_item(self, thing, item):
        thing.data = self._mesh(item["mesh"], item["mesh_data"])
        thing.material_slots[0].link = "OBJECT"
        thing.matrix_world = matrix(item["world"])
        thing.visible_shadow = item["cast_shadows"]
        values = item["material"]
        bsdf = thing.material_slots[0].material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = values["base_color"]
        bsdf.inputs["Metallic"].default_value = values["metallic"]
        bsdf.inputs["Roughness"].default_value = values["roughness"]
        bsdf.inputs["Emission Color"].default_value = (*values["emissive"], 1.0)
        bsdf.inputs["Emission Strength"].default_value = values["emissive_strength"]
        bsdf.inputs["Alpha"].default_value = values["alpha"]

    # -- paths: RShape2D and RCurve3D as Blender curves ------------------------------

    def _path_object(self, scene, key):
        """A path as two curve objects: its fill (a flat 2D curve, filled)
        and its stroke (a curve given a round thickness), both unlit
        like manimx's own 2D drawing. Returns the fill."""
        _, uid, version = key
        fill = bpy.data.curves.new(f"fill {uid}.{version}", "CURVE")
        fill.dimensions, fill.fill_mode = "2D", "BOTH"
        stroke = bpy.data.curves.new(f"stroke {uid}.{version}", "CURVE")
        stroke.dimensions, stroke.fill_mode = "3D", "FULL"
        stroke.bevel_resolution, stroke.use_fill_caps = 3, True
        things = []
        for data in (fill, stroke):
            data.materials.append(_flat_material(data.name))
            thing = bpy.data.objects.new(data.name, data)
            thing.rotation_mode = "QUATERNION"
            scene.collection.objects.link(thing)
            things.append(thing)
        scene.strokes[things[0].name] = things[1]
        scene.pool[key] = things[0]
        return things[0]

    def _update_path(self, scene, fill, item, order):
        stroke = scene.strokes[fill.name]
        path = item["path"]
        if path["points"] is not None:
            points = np.frombuffer(path["points"], np.float32).reshape(-1, 4, 3)
            _splines(fill.data, points, closed=True)
            _splines(stroke.data, points, closed=False)
        # Coplanar paths are drawn in order (later on top): each sits a
        # hair in front of the one before it, along its own normal.
        world = matrix(item["world"])
        normal = world.col[2].to_3d()
        if normal.length > 0:
            world.translation += normal.normalized() * (order * 1e-4)
        for thing in (fill, stroke):
            thing.matrix_world = world
            thing.visible_shadow = item["cast_shadows"]
        color, opacity = path["fill"] or ((0.0, 0.0, 0.0), 0.0)
        _set_flat(fill, color, opacity)
        color, opacity, width = path["stroke"]
        stroke.data.bevel_depth = width / 2
        _set_flat(stroke, color, opacity if width > 0 else 0.0)
        self.touched.add(stroke)

    def _light(self, scene, light):
        key = ("light", light["uid"])
        thing = scene.pool.get(key)
        if thing is None:
            kind = {"directional": "SUN", "point": "POINT", "spot": "SPOT"}[light["kind"]]
            thing = bpy.data.objects.new(f"light {light['uid']}", bpy.data.lights.new("light", kind))
            thing.rotation_mode = "QUATERNION"
            scene.collection.objects.link(thing)
            scene.pool[key] = thing
        self._update_light(thing, light)
        self.touched.add(thing)
        return thing

    def _update_light(self, thing, light):
        data = thing.data
        thing.matrix_world = matrix(light["world"])  # Blender lights shine along their local -z too
        data.color = light["color"]
        data.use_shadow = light["cast_shadows"]
        if data.type == "SUN":
            data.energy = light["intensity"]
            data.angle = light["size"]
        else:
            data.energy = 4 * math.pi * light["intensity"]
            data.shadow_soft_size = light["size"]
        if data.type == "SPOT":
            inner, outer = light["cone"]
            data.spot_size = 2 * outer
            data.spot_blend = 1.0 - inner / outer if outer > 0 else 0.0

    def _show(self, uid):
        """Render the objects scene ``uid`` shows now, and nothing else;
        the objects whose visibility changed count as touched."""
        for other in self.scenes.values():
            shown = other.shown() if other.uid == uid else set()
            for thing in other.objects():
                hidden = thing not in shown or thing.get("transparent", False)
                if thing.hide_render != hidden:
                    thing.hide_render = hidden
                    self.touched.add(thing)

    # -- a frame ----------------------------------------------------------------

    def _set_up(self, message, frame):
        """Apply ``frame``'s changes and settings (a frame message, or one
        frame of a bake)."""
        uid = frame["scene"]
        scene = self.scenes.get(uid) or self.scenes.setdefault(uid, Scene(uid))
        self.apply(scene, frame["changes"])
        self._show(uid)
        self._place_camera(frame["camera"])
        self._default_light(scene, frame)
        self.background.inputs["Color"].default_value = (*frame["ambient"], 1.0)
        self.background.inputs["Strength"].default_value = 1.0
        cycles = self.scene.cycles
        cycles.samples = message["samples"]
        cycles.use_denoising = message["denoise"]
        cycles.denoiser = "OPENIMAGEDENOISE"
        width, height = message["size"]
        self.scene.render.resolution_x, self.scene.render.resolution_y = width, height

    def frame(self, message):
        if self.baking or any(thing.animation_data for thing in bpy.data.objects):
            Keys.clear()
            self.baking = False
        self._set_up(message, message)
        self.scene.render.filepath = str(self.folder / "frame.exr")
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError:
            if not self.gpu:
                raise
            # The GPU may be out of memory: Cycles on the processor then.
            print("manimx: the GPU could not render; rendering on the CPU from now on", flush=True)
            self.gpu = False
            self.scene.cycles.device = "CPU"
            self.scene.cycles.denoising_use_gpu = False
            bpy.ops.render.render(write_still=True)
        return self._picture(self.scene.render.filepath, message["exposure"])

    def bake(self, message, send):
        """Record every frame of ``message`` as keyframes, render them as
        one animation and ``send`` each picture as it is written."""
        Keys.clear()
        self.baking = True
        keys = Keys()
        frames = message["frames"]
        for number, frame in enumerate(frames, start=1):
            if number == 1:
                self.touched = {thing for scene in self.scenes.values() for thing in scene.objects()}
            self._set_up(message, frame)
            if number == 1:  # everything that exists, at its first values
                self.touched |= {thing for scene in self.scenes.values() for thing in scene.objects()}
            self._record(keys, number)
        keys.write()
        self.scene.frame_start, self.scene.frame_end = 1, len(frames)
        self.scene.render.filepath = str(self.folder / "bake_")
        self.scene.render.use_file_extension = True

        def written(scene, _=None):
            number = scene.frame_current
            path = scene.render.frame_path(frame=number)
            send({"frame": number - 1, "pixels": self._picture(path, frames[number - 1]["exposure"])})
            Path(path).unlink(missing_ok=True)

        bpy.app.handlers.render_write.append(written)
        try:
            bpy.ops.render.render(animation=True)
        finally:
            bpy.app.handlers.render_write.remove(written)
        if message.get("blend"):
            bpy.ops.wm.save_as_mainfile(filepath=message["blend"], copy=True)
        return {"done": len(frames)}

    def _record(self, keys, number):
        """Record what changed in frame ``number``: the touched objects and
        their data, the camera, the default light and the ambient light."""
        for thing in self.touched:
            keys.record(thing, "hide_render", number)
            for path in ("location", "rotation_quaternion", "scale"):
                keys.record(thing, path, number)
            data = thing.data
            if thing.type == "MESH":
                tree = thing.material_slots[0].material.node_tree
                bsdf = tree.nodes["Principled BSDF"]
                for name in ("Base Color", "Metallic", "Roughness", "Emission Color", "Emission Strength", "Alpha"):
                    keys.record(tree, f'nodes["Principled BSDF"].inputs[{bsdf.inputs.find(name)}].default_value', number)
            elif thing.type == "CURVE":
                tree = data.materials[0].node_tree
                keys.record(tree, 'nodes["Color"].outputs[0].default_value', number)
                keys.record(tree, 'nodes["Opacity"].inputs[0].default_value', number)
                keys.record(data, "bevel_depth", number)
            elif thing.type == "LIGHT":
                for path in ("color", "energy", "angle" if data.type == "SUN" else "shadow_soft_size"):
                    keys.record(data, path, number)
                if data.type == "SPOT":
                    keys.record(data, "spot_size", number)
                    keys.record(data, "spot_blend", number)
        self.touched = set()
        for path in ("location", "rotation_quaternion", "scale"):
            keys.record(self.camera, path, number)
        for path in ("angle", "ortho_scale", "clip_start", "clip_end"):
            keys.record(self.camera.data, path, number)
        if self.default_light is not None:
            keys.record(self.default_light, "hide_render", number)
            keys.record(self.default_light, "rotation_quaternion", number)
        keys.record(self.scene.world.node_tree, 'nodes["Background"].inputs[0].default_value', number)

    def _place_camera(self, values):
        camera = self.camera.data
        self.camera.rotation_mode = "QUATERNION"
        self.camera.matrix_world = Matrix(values["matrix"])
        if values["field_of_view"] is None:
            camera.type = "ORTHO"
            camera.ortho_scale = values["frame_height"]
        else:
            camera.type = "PERSP"
            camera.angle = values["field_of_view"]
        camera.clip_start, camera.clip_end = values["near"], values["far"]

    def _default_light(self, scene, frame):
        """The core's key light for a scene without lights: intensity 3
        from above, to the right of and behind the camera."""
        wanted = frame["default_lights"] and not scene.lights
        if wanted and self.default_light is None:
            self.default_light = bpy.data.objects.new("default light", bpy.data.lights.new("default light", "SUN"))
            self.default_light.rotation_mode = "QUATERNION"
            self.scene.collection.objects.link(self.default_light)
        if self.default_light is None:
            return
        self.default_light.hide_render = not wanted
        camera = Matrix(frame["camera"]["matrix"])
        right, up, backwards = (camera.col[index].to_3d() for index in range(3))
        direction = -(up - 0.6 * right + 0.8 * backwards)
        self.default_light.rotation_quaternion = Vector(direction).to_track_quat("-Z", "Y")
        self.default_light.data.energy = 3.0
        self.default_light.data.angle = 0.03

    def _picture(self, path, exposure):
        image = oiio.ImageInput.open(str(path))
        spec = image.spec()
        pixels = image.read_image(0, 0, 0, 4, "float")
        image.close()
        pixels = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, 4)
        pixels[..., :3] *= exposure
        return pixels.astype(np.float16).tobytes()


def _splines(curve, points, closed):
    """Set ``curve``'s splines to the cubic Béziers ``points`` (``(n, 4,
    3)``: start, two handles, end per curve), one spline per run of curves
    that join. A run whose end meets its start is cyclic; with ``closed``
    (a fill) every run is."""
    curve.splines.clear()
    if len(points) == 0:
        return
    gaps = np.linalg.norm(points[1:, 0] - points[:-1, 3], axis=1)
    for run in np.split(points, np.flatnonzero(gaps > 1e-6) + 1):
        cyclic = closed or (len(run) > 1 and np.linalg.norm(run[0, 0] - run[-1, 3]) <= 1e-6)
        anchors = len(run) if cyclic else len(run) + 1
        spline = curve.splines.new("BEZIER")
        spline.bezier_points.add(anchors - 1)
        for index, point in enumerate(spline.bezier_points):
            point.handle_left_type = point.handle_right_type = "FREE"
            if index < len(run):
                point.co = run[index, 0]
                point.handle_right = run[index, 1]
            else:  # the end of an open run
                point.co = point.handle_right = run[-1, 3]
            if index > 0:
                point.handle_left = run[index - 1, 2]
            elif cyclic and np.linalg.norm(run[0, 0] - run[-1, 3]) <= 1e-6:
                point.handle_left = run[-1, 2]
            else:
                point.handle_left = point.co  # a fill closed by a straight line
        spline.use_cyclic_u = bool(cyclic)


def _flat_material(name):
    """An unlit material, as manimx draws paths: the camera sees the color
    as it is (an emission), while every other ray sees a matte surface of
    that color, so a path casts shadows and shows in reflections without
    lighting what is around it. Mixed with transparency by the opacity."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    color = nodes.new("ShaderNodeRGB")
    color.name = "Color"
    emission = nodes.new("ShaderNodeEmission")
    matte = nodes.new("ShaderNodeBsdfDiffuse")
    path = nodes.new("ShaderNodeLightPath")
    seen = nodes.new("ShaderNodeMixShader")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    opacity = nodes.new("ShaderNodeMixShader")
    opacity.name = "Opacity"
    links.new(color.outputs[0], emission.inputs["Color"])
    links.new(color.outputs[0], matte.inputs["Color"])
    links.new(path.outputs["Is Camera Ray"], seen.inputs[0])
    links.new(matte.outputs[0], seen.inputs[1])
    links.new(emission.outputs[0], seen.inputs[2])
    links.new(clear.outputs[0], opacity.inputs[1])
    links.new(seen.outputs[0], opacity.inputs[2])
    links.new(opacity.outputs[0], output.inputs["Surface"])
    return material


def _set_flat(thing, color, opacity):
    """Set a path object's color and opacity; one fully transparent is not
    rendered at all (``Renderer._show``)."""
    nodes = thing.data.materials[0].node_tree.nodes
    nodes["Color"].outputs[0].default_value = (*color, 1.0)
    nodes["Opacity"].inputs[0].default_value = opacity
    thing["transparent"] = opacity <= 0.0


def main():
    socket, key, folder = sys.argv[sys.argv.index("--") + 1 :][:3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    renderer = Renderer(folder)
    with Listener(socket, family="AF_UNIX", authkey=bytes.fromhex(key)) as listener, listener.accept() as connection:
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return  # manimx is gone
            if message["op"] == "quit":
                return
            try:
                if message["op"] == "bake":
                    connection.send(renderer.bake(message, connection.send))
                else:
                    connection.send({"pixels": renderer.frame(message)})
            except Exception:  # noqa: BLE001 - every error goes back to manimx
                connection.send({"error": traceback.format_exc()})


main()
