# 21: Minimal dope-sheet view

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A dope-sheet view in the Local app.

- It lists nodes by `NodeKey` with their keys.
- You can drag keys and add or delete them. Each change sends `SetKeys` through the port and updates the live timeline at once.
- Undo works, and orphans are shown for reattaching.
- It is designed for non-programmers: drag and plain words.

**Blocked by:** 20 Edit layer, 05 WallClock, WebSocket port adapter, audience view

**Status:** resolved

- [x] Editing a key changes the preview right away and autosaves the sidecar file
- [x] Undo and redo work

## Answer

`manimx/web/dopesheet.py` (`python -m manimx.web.dopesheet module:Scene [folder]`) with
`static/dopesheet.html`. A `DopeSheetPort` on the new port (ADR-0001): SetKeys,
RemoveCurve, Undo, Redo, Seek, Reattach up; Frame and Changed down over the audience
view's WebSocket adapter. Every edit runs on the EditLayer, autosaves
`edits/<Scene>.json`, re-prepares and sends a new picture. Only number-valued
RootSignal fields are offered; a curve on a DerivedSignal is now an orphan, and a
one-key curve no longer panics the core. Tests: `tests/test_dope_sheet.py`.
