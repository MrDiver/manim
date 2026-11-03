Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 

## Question

Should the world contract (`core/src/world/mod.rs`) gain `Move`/`Remove` changes so that a regroup no longer forces a Reset? Should a selection that does not own its nodes exist beside the owning `Group`?

## Answer

Yes: add `Change::Remove{places}` and `Change::Move{from,to}`, needed from phase 5 or when live games remove nodes. Removed nodes stay hidden until a deferred `compact()`. The non-owning selection is still open. See prototypes/evaluator/FINDINGS.md.

Built in live-runtime ticket 23: `Remove{places}` only (a move is a
`Set` into another place). Non-owning selection: not in the world
contract; a selection is a scene-side list of nodes, `Group` the only
owner (see that ticket's Answer).
