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

**Traced (review, br-review).** Lazy lists, 300 ticks, a `next()` at
tick 120 (Resolver.sync next to Resolver.encode, comparing each Set's
node with the last one of its uid): 5279 Sets, about 18 a tick. Of
these, 4502 change no value at all: they are leaves (the glyphs of a
`Write`/`FadeIn`, 108 at a time) whose world matrix and alpha change
while their own transform, points, fill and stroke stay; 297 carry a
new Fill and Stroke (the fade changes their opacity: new versions, so
both go whole, about 100 B), 272 new Points (Write draws the outline
on), 24 all three. So the bytes are mostly honest motion: a Set is
about 300 B, of which the world matrix (128 B) and alpha are what
changed and about 100 B (the node's uid, transform, alpha and value
references) repeat the node unchanged.

Not fixed in this pass: the win would be a "same node as last sent for
this uid" reference in a Set (about a third of a Set), which needs a
node table on both sides with the forget rule, a new tag and its round
trip tests; that is not a cheap change. What was cheap is fixed: the
port sent the view's encoded settings (236 B at 1280x720) with every
update; it now sends them only when they change (`SceneStream`).

| Port's SceneUpdate per tick | before | after |
|---|---|---|
| Lazy lists, median | 5551 + 236 (view) + 14 = 5801 B | 5571 B |
| Lazy lists, mean | 6037 + 250 = 6287 B | 6058 B |
| Pong, held slide | 7 + 236 + 14 = 257 B | 21 B |

(The update bytes themselves are unchanged; "after" measured with
`SceneStream.update(...).to_bytes()`, "before" is the update plus the
view and the old header.)
