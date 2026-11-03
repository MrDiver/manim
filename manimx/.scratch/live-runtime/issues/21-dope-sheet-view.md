# 21: Minimal dope-sheet view

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A dope-sheet view in the Local app.

- It lists nodes by `NodeKey` with their keys.
- You can drag keys and add or delete them. Each change sends `SetKeys` through the port and updates the live timeline at once.
- Undo works, and orphans are shown for reattaching.
- It is designed for non-programmers: drag and plain words.

**Blocked by:** 20 Edit layer, 05 WallClock, WebSocket port adapter, audience view

**Status:** ready-for-agent

- [ ] Editing a key changes the preview right away and autosaves the sidecar file
- [ ] Undo and redo work
