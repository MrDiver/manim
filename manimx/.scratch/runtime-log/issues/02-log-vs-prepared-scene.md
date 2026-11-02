Type: grilling
Status: open
Blocked by: 

## Question

Should `PreparedScene` grow (become appendable, with a frontier at "now"), or should a separate Log type sit beside it? What happens to the Evaluator/ScenePlan, the `Timeline.live` and `fire` hooks, and Segment/split markers in each option? The recommendation so far is to grow `PreparedScene`.
