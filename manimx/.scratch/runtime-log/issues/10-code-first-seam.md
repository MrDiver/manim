Type: grilling
Status: resolved (proposed, pending user review)
Blocked by: 01

## Question

What does the Python interface for single tasks look like without the GUI (render one scene, play one deck, record one take)? The GUI and a later web playground must use the same seam.

## Answer

Python uses SceneRunner, PresentationRunner, Performance, record/render_take and drivers.render directly, with no GUI. Views use the port from ADR-0001 (Input/UICommand up; Frame/LogGrown/Changed down), with a WebSocket adapter in the local app and an in-page adapter in the browser app. Nothing suspends, so the browser only calls advance(now) once per animation frame. See design.md §3.1 and §3.7.
