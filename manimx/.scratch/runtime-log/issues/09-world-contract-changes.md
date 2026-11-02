Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 

## Question

Should the world contract (`core/src/world/mod.rs`) gain `Move`/`Remove` changes so that a regroup no longer forces a Reset? Should a selection that does not own its nodes exist beside the owning `Group`?

## Answer

Yes: add `Change::Remove{places}` and `Change::Move{from,to}`, needed from phase 5 or when live games remove nodes. Removed nodes stay hidden until a deferred `compact()`. The non-owning selection is still open. See prototypes/evaluator/FINDINGS.md.
