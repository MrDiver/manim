# 11: Widgets

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `Slider`, `Button` and `Toggle` are nodes that own a value `RootSignal`. `Input("widget:<name>", v)` sets that value at "now".

- Continuous reactions come through `DerivedSignal`s of the value.
- Discrete reactions come through `self.on("widget:<name>", fn)`.
- Dragging a widget in the audience view sends inputs through the port.

**Blocked by:** 08 Handlers and fragments, 05 WallClock, WebSocket port adapter, audience view

**Status:** resolved

- [x] Runner tests: a slider drives a derived rotation, and a button triggers a handler
- [x] Drag and click work in the audience view
- [x] Widget errors give plain-language messages

## Answer

`Widget` (core, `animation/nodes/widget.py`) is a Group owning a `value` RootSignal; `Slider`, `Button` (counts presses) and `Toggle` (0/1) are in `userland/widgets.py`. `SceneRunner` sets the value of `widget:<name>` as a fragment, then runs handlers. The port maps a new up-message `Pointer(action, x, y)` (picture fractions) to a widget by unprojecting through the slide camera; a press on no widget is Next. Inputs always carry the new value, so recordings replay without widget state. The example deck has a `Knobs` slide (drag turns the square). Tests: `tests/test_widgets.py`.
