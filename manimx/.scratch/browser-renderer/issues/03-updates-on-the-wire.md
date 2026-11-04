# 03: Scene changes travel as bytes

**What to build:** The renderer's input, world `Update`s (Reset, Append, Set, Remove, with their leaves' values) and a view's settings (camera, size, render settings), encode to bytes and decode back exactly. This is the stream the port sends a browser instead of pictures.

- A `Set` of a moving leaf is small (its place, matrix and alpha), so an animation costs bytes per changed leaf, not per pixel.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Round trip of every Change kind, tested in Rust
- [ ] Python can get the encoded Updates of a live slide each tick (for the port)
- [ ] Bytes per tick measured on the lazy lists deck and Pong
