"""Renderers besides the core's: a scene's ``backend`` (``Scene.backend``,
:class:`~manimx.renderer.Backend`) says which one draws it.

Every backend is sent the same thing, a scene's changes in world space
(``manimx._core.Resolver``, the core's resolve/), and gives the core's
compositor a picture of each view, which it puts with the other views,
tone maps and blurs like the core's own renders.

- :mod:`.cycles`: Blender's path tracer, in a Blender process.
"""
