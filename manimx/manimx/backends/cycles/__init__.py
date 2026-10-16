"""The Cycles backend: scenes with ``backend = Backend.CYCLES`` rendered
by Blender's path tracer::

    class Room(Scene):
        backend = Backend.CYCLES

        def construct(self):
            self.add(Shape3D(box_mesh(1, 1, 1), color=BLUE), DirectionalLight())

What happens per frame::

    tree ──Resolver──▶ changes ──▶ Blender process ──Cycles──▶ picture ──▶ compositor
         (the core)                (blender_process.py)

One Blender process per :class:`CyclesRenderer`, started on its first
frame and kept until it is dropped. It keeps the scene (objects, meshes,
materials, lights) and is sent only what changed: the same changes the
core's renderer gets. For each frame it renders one still with Cycles
and sends back the lit layer (linear, premultiplied RGBA); the
compositor tone maps it and puts it with the other views. The renders
of motion blur are stills of their own, so they cost a Cycles render
each.

What it draws: ``RShape3D`` meshes (base color, metallic, roughness,
emissive, opacity; no textures or surface shaders), the three lights,
the camera (no depth of field yet) and the ambient light. Anything else
raises ``NotImplementedError`` naming it.

Blender must be installed (``blender`` on PATH).
"""

from .client import CyclesRenderer

__all__ = ["CyclesRenderer"]
