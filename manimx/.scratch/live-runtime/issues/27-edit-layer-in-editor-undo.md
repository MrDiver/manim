# 27: Edit-layer commands in the project editor's undo

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `SetKeys` and `RemoveCurve` (`manimx/animation/edit_layer.py`) return their inverse, and the dope sheet (`manimx/web/dopesheet.py`) keeps its own undo and redo lists for them. The project editor (`manimx/web/editing.py`) has its own undo history (`_undo`, `undo()`, `redo()`, `history()`). Hook the edit-layer commands into that one history, so a single undo in the editor steps back over clip edits and hand-set keys alike.

**Blocked by:** 20 Edit layer, 21 Dope sheet view

**Status:** needs-triage

- [ ] A SetKeys made in the editor is undone and redone by the editor's undo/redo
- [ ] Undo labels show the edit-layer command's label
