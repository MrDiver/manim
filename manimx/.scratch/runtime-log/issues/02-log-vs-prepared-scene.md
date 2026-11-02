Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 

## Question

Should `PreparedScene` grow (become appendable, with a frontier at "now"), or should a separate Log type sit beside it? What happens to the Evaluator/ScenePlan, the `Timeline.live` and `fire` hooks, and Segment/split markers in each option? The recommendation so far is to grow `PreparedScene`.

## Answer

Grow `PreparedScene`; there is no separate Log type. Fragments and `RecordedChunk`s are appended, a frontier marks "now", and placement orders are unique across the scene. See design.md §3.2 and prototypes/fragments and prototypes/live.
