Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 02

## Question

What are widgets? Widgets as RootSignals written by input, with `DerivedSignal` for continuous reactions and handlers for discrete ones. Decide how a widget's value is captured in the Log and how a widget looks in offline video.

## Answer

A widget is a Node owning a RootSignal value. `Input("widget:<name>", v)` sets it at now. Continuous reactions come from DerivedSignals; discrete ones from `on(...)` handlers. See design.md §3.4 and prototypes/live.
