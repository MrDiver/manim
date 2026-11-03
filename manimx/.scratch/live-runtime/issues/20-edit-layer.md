# 20: Edit layer

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** Hand edits on top of code, never written back to Python.

- **`Node.named` flag:** replaces detecting a default name from the uid pattern.
- **`NodeKey`:** the node's explicit name, else `<Class>#<n>`, else `camera`. Keys that no longer resolve become orphans, never dropped.
- **`EditCurve`:** ABSOLUTE curves override the code and splice into the track by time; RELATIVE curves add an offset and go last on the track.
- **Storage:** a sidecar `edits/<Scene>.json`.
- **Commands:** `SetKeys` (its inverse is the old keys) and `RemoveCurve`.

**Blocked by:** 02 SceneRunner(VirtualClock) behind prepare()

**Status:** resolved

- [x] Tests go through `SetKeys` and its undo, then sample the values
- [x] Keys survive code edits that keep names; orphans appear when a node goes away
- [x] Port the edit-layer prototype tests

## Answer

`manimx/animation/edit_layer.py`: `node_keys`, `EditCurve`, `EditLayer` (sidecar `edits/<Scene>.json`, `run(command) -> inverse`), `SetKeys`, `RemoveCurve`, `apply_edit_layer(prepared, layer) -> orphans`. `Node.named` added. ABSOLUTE curves splice in by time with fractional unique orders; RELATIVE curves go last. Commands are not `UICommand` subclasses yet (that would make animation import web); wiring into `ProjectEditor` is left for the editor ticket. Tests: `tests/test_edit_layer.py` (14).
