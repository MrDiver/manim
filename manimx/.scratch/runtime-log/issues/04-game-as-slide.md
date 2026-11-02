Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 01, 02

## Question

How does a game-like scene run as a slide? Decide what ends a slide (code, input, or the presenter), how inputs reach the scene, how the deck moves to the next slide, and what of a live slide is recorded so it can be played back as video.

## Answer

A game is a live part: `play_live(simulation)` holds on `<name>:end`, and the outro is a handler on that event. The same scene works standalone under a WallClock. See design.md §3.3 and prototypes/games and live.
