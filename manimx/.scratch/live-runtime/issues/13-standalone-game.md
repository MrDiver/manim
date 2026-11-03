# 13: Standalone game on a WallClock

Spec: [../../runtime-log/spec.md](../../runtime-log/spec.md)

**What to build:** A game scene can be played on its own in the Local app, with a `WallClock` and keyboard input through the port. The same scene also works as a slide in a deck.

**Blocked by:** 12 play_live games, 05 WallClock, WebSocket port adapter, audience view

**Status:** resolved

- [x] An example game is playable standalone and as a slide
- [x] Its end event runs the outro in both cases

## Answer

`manimx/examples/pong.py` (`Pong`, keys A/D) is the third slide of
`slide_deck:Deck` and runs alone with
`python -m manimx.web.present manimx.examples.pong:Pong` (`present` now
wraps a plain Scene in a one-slide Presentation). The views send key
releases (`key:<k>` False) so `held` works; `SceneRunner.live_view` now
shows the game's tree (it showed the hold's frame before);
`offline_timeline` gives a live part's hold 0 s. Tests:
`tests/test_pong_example.py`.
