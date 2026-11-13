"""Sources: where a scene's animation comes from (ADR-0003, layer 2).

Code (a Scene's ``construct()``) is one source; this package holds the
others that are data rather than code:

======================  =====================================================
``document.py``         a scene document: nodes and their keys as JSON, made
                        and edited in a GUI, compiled like any scene
======================  =====================================================

Hand-set keys on a code scene (``EditLayer``, animation/edit_layer.py)
and recordings of inputs (``InputTake``, ``Performance``,
manimx.playback) are sources too; they live beside what they are
applied to.
"""

from .document import NodeSpec, SceneDocument, document_scene

__all__ = ["NodeSpec", "SceneDocument", "document_scene"]
