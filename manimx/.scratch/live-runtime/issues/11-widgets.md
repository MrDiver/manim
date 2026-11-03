# 11: Widgets

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** `Slider`, `Button` and `Toggle` are nodes that own a value `RootSignal`. `Input("widget:<name>", v)` sets that value at "now".

- Continuous reactions come through `DerivedSignal`s of the value.
- Discrete reactions come through `self.on("widget:<name>", fn)`.
- Dragging a widget in the audience view sends inputs through the port.

**Blocked by:** 08 Handlers and fragments, 05 WallClock, WebSocket port adapter, audience view

**Status:** ready-for-agent

- [ ] Runner tests: a slider drives a derived rotation, and a button triggers a handler
- [ ] Drag and click work in the audience view
- [ ] Widget errors give plain-language messages
