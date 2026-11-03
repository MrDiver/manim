# 26: Editor preview on the port

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** The project editor's preview (`manimx/web/server.py`) still gets pictures and changes over its own HTTP API: `GET /api/frame` per picture and the `GET /api/changes?since=` long-poll. Every other view (audience, presenter, Player, dope sheet) uses the port (ADR-0001, `manimx/web/port.py`). Move the editor preview onto the port too: `Frame` and `Changed` down, its edits up, so it works the same in the browser app.

**Blocked by:** none

**Status:** needs-triage

- [ ] The editor preview receives Frame/Changed through a port adapter
- [ ] `/api/changes` long-poll removed (or kept only as a fallback, decided in triage)
