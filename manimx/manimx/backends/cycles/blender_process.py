"""The Blender side of the Cycles backend, run by Blender itself::

    blender --background --factory-startup --python blender_process.py -- SOCKET KEY FOLDER

It listens on SOCKET (a Unix socket, authenticated with the hex KEY),
keeps the scenes it is sent as Blender objects and renders a still per
frame message (the messages are described in client.py). It imports
nothing of manimx: it runs in Blender's own Python, with Blender's numpy
and OpenImageIO.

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
from mathutils import Matrix, Vector


def matrix(world):
    """A Blender matrix of 16 numbers given column by column."""
    return Matrix([[world[column * 4 + row] for column in range(4)] for row in range(4)])


class Scene:
    """One manimx scene: a collection of its objects, in manimx's order."""

    def __init__(self, uid):
        self.collection = bpy.data.collections.new(f"scene {uid}")
        bpy.context.scene.collection.children.link(self.collection)
        self.items = []
        self.lights = []

    def clear(self):
        for item in self.items + self.lights:
            bpy.data.objects.remove(item, do_unlink=True)
        self.items, self.lights = [], []


class Renderer:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.scene = bpy.context.scene
        self.meshes = {}
        """Blender meshes by manimx mesh version."""
        self.scenes = {}
        self.default_light = None
        self.gpu = self._use_gpu()
        render = self.scene.render
        render.engine = "CYCLES"
        render.film_transparent = True  # the compositor puts the background
        render.resolution_percentage = 100
        render.image_settings.file_format = "OPEN_EXR"
        render.image_settings.color_mode = "RGBA"
        render.image_settings.color_depth = "32"
        render.filepath = str(self.folder / "frame.exr")
        self.scene.view_settings.view_transform = "Standard"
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
                scene.items += [self._item(scene, item) for item in change[1]]
                scene.lights += [self._light(scene, light) for light in change[2]]
            elif kind == "set_item":
                self._update_item(scene.items[change[1]], change[2])
            elif kind == "set_light":
                self._update_light(scene.lights[change[1]], change[2])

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

    def _item(self, scene, item):
        mesh = self._mesh(item["mesh"], item["mesh_data"])
        thing = bpy.data.objects.new(f"item {item['uid']}", mesh)
        scene.collection.objects.link(thing)
        thing.material_slots[0].link = "OBJECT"
        material = bpy.data.materials.new(f"material {item['uid']}")
        material.use_nodes = True
        thing.material_slots[0].material = material
        self._update_item(thing, item)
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

    def _light(self, scene, light):
        kind = {"directional": "SUN", "point": "POINT", "spot": "SPOT"}[light["kind"]]
        thing = bpy.data.objects.new(f"light {len(scene.lights)}", bpy.data.lights.new("light", kind))
        scene.collection.objects.link(thing)
        self._update_light(thing, light)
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

    # -- a frame ----------------------------------------------------------------

    def frame(self, message):
        uid = message["scene"]
        scene = self.scenes.get(uid) or self.scenes.setdefault(uid, Scene(uid))
        self.apply(scene, message["changes"])
        for other, kept in self.scenes.items():
            kept.collection.hide_render = other != uid
        self._place_camera(message)
        self._default_light(scene, message)
        cycles = self.scene.cycles
        cycles.samples = message["samples"]
        cycles.use_denoising = message["denoise"]
        cycles.denoiser = "OPENIMAGEDENOISE"
        width, height = message["size"]
        self.scene.render.resolution_x, self.scene.render.resolution_y = width, height
        self.background.inputs["Color"].default_value = (*message["ambient"], 1.0)
        self.background.inputs["Strength"].default_value = 1.0
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError:
            if not self.gpu:
                raise
            # The GPU may be out of memory: Cycles on the processor then.
            print("manimx: the GPU could not render; rendering on the CPU from now on", flush=True)
            self.gpu = False
            self.scene.cycles.device = "CPU"
            bpy.ops.render.render(write_still=True)
        return self._picture(message["exposure"])

    def _place_camera(self, message):
        values = message["camera"]
        camera = self.camera.data
        self.camera.matrix_world = Matrix(values["matrix"])
        if values["field_of_view"] is None:
            camera.type = "ORTHO"
            camera.ortho_scale = values["frame_height"]
        else:
            camera.type = "PERSP"
            camera.angle = values["field_of_view"]
        camera.clip_start, camera.clip_end = values["near"], values["far"]

    def _default_light(self, scene, message):
        """The core's key light for a scene without lights: intensity 3
        from above, to the right of and behind the camera."""
        wanted = message["default_lights"] and not scene.lights
        if wanted and self.default_light is None:
            self.default_light = bpy.data.objects.new("default light", bpy.data.lights.new("default light", "SUN"))
            self.scene.collection.objects.link(self.default_light)
        if self.default_light is None:
            return
        self.default_light.hide_render = not wanted
        camera = Matrix(message["camera"]["matrix"])
        right, up, backwards = (camera.col[index].to_3d() for index in range(3))
        direction = -(up - 0.6 * right + 0.8 * backwards)
        self.default_light.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
        self.default_light.data.energy = 3.0
        self.default_light.data.angle = 0.03

    def _picture(self, exposure):
        image = oiio.ImageInput.open(self.scene.render.filepath)
        spec = image.spec()
        pixels = image.read_image(0, 0, 0, 4, "float")
        image.close()
        pixels = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, 4)
        pixels[..., :3] *= exposure
        return pixels.astype(np.float16).tobytes()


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
                connection.send({"pixels": renderer.frame(message)})
            except Exception:  # noqa: BLE001 - every error goes back to manimx
                connection.send({"error": traceback.format_exc()})


main()
