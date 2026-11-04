# 03: Scene changes travel as bytes

**What to build:** The renderer's input, world `Update`s (Reset, Append, Set, Remove, with their leaves' values) and a view's settings (camera, size, render settings), encode to bytes and decode back exactly. This is the stream the port sends a browser instead of pictures.

- A `Set` of a moving leaf is small (its place, matrix and alpha), so an animation costs bytes per changed leaf, not per pixel.

**Blocked by:** 01

**Status:** done

- [x] Round trip of every Change kind, tested in Rust
- [x] Python can get the encoded Updates of a live slide each tick (for the port)
- [x] Bytes per tick measured on the lazy lists deck and Pong

## Comments

Measured with `Resolver.encode(runner.live_frame())`, 300 ticks at 60 per
second, `next()` after 2 s (core/src/wire/, tests/test_wire.py):

| Deck | first tick (Reset) | median tick | mean tick | largest tick |
|---|---|---|---|---|
| `manimx.examples.lazy_lists:LazyLists` | 7914 B | 5486 B | 6031 B | 221178 B (the next slide's Reset) |
| `manimx.examples.pong:Pong` | 6803 B | 7 B | 145 B | 6808 B |

A Set of a leaf that only moves is about 240 bytes (place, matrix, alpha,
the node's uid, transform and alpha, references to its values). Lazy
lists' ticks are larger: they carry values with new versions, which go
whole (which of its animations make them is not traced yet); 5.5 KB a
tick is about 330 KB/s at 60 fps.
