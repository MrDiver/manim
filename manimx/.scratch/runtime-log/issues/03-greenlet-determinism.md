Type: prototype
Status: resolved (proposed, pending user review)
Blocked by: 02

## Question

Does a `construct()` suspended with greenlet, while it waits on live inputs, replay into the identical Log every time, both live and offline on a virtual clock? Build a throwaway prototype that records inputs, replays them, and compares the two Logs.

## Answer

Obsolete as framed: greenlet was dropped (ADR-0002). Determinism comes from stamping inputs onto ticks and replaying them on a VirtualClock, which tests prove in prototypes/fragments, games and live.
