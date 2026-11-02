# Edit layer: keyframes over code

Saved from agent E's report; the agent itself could not write this file. Code is in `edit_layer.py` in this folder, and `test_edit_layer.py` has 5 passing tests (root venv, `--no-cov`).

## Identity: `NodeKey`

A node's key is, in order of preference:

- its explicit `name`, when one was given
- otherwise `<Class>#<n>`, counted in the order nodes are held in the scene
- `camera` for the scene camera

After a `Square()` is inserted in code, curves keyed `"ball"` and `"camera"` still land on the right nodes. An index key shifts only when a node of the same class is inserted earlier; a test covers this.

Keys that no longer resolve come back as **orphans** for the UI to reattach; they are never dropped silently.

Telling a default name apart currently relies on the uid pattern. A real `Node.named` flag is needed.

## Merge rule

A curve joins the signal's `SignalTrack` by time: after the code entries that start at or before its first key, and before later ones.

- **ABSOLUTE** overrides the code's value and holds its last value until code changes the signal again.
- **RELATIVE** adds an offset to whatever code does.

Live-handler fragments need the same splice, so this proposes one shared `SignalTrack.insert`.

## Bug found in the core path

`plan.py` keys contributions by `placement.order` across the whole scene. Two edit curves with the same order made the core give the ball the camera's curve. The prototype works around it with unique fractional orders.

**Any appending (fragments, edits) needs globally unique placement orders.**

## Core

Curves reach Rust through the existing `Keyframes` contribution. `evaluate` and `state_at` agree.

## Storage and undo

- Curves are stored in a sidecar file `edits/<Scene>.json` next to `manimx.json`.
- Edits go through a `SetKeys` UICommand. Its inverse is another `SetKeys` holding the old keys.

## Camera paths (proposed, not prototyped)

`CameraPath`: a path node plus a progress curve, driving the camera through a `DerivedSignal`.

## New names

- **Introduced:** `EditCurve`, `EditLayer`, `EditedKeys`, `apply_edit_layer`, `node_keys`, `CAMERA_KEY`
- **Proposed:** `SignalTrack.insert`, `Node.named`, `SetKeys`, `RemoveCurve`, `CameraPath`
