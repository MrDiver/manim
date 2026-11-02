Type: prototype
Status: open
Blocked by: 02

## Question

Does a `construct()` suspended with greenlet, while it waits on live inputs, replay into the identical Log every time, both live and offline on a virtual clock? Build a throwaway prototype that records inputs, replays them, and compares the two Logs.
