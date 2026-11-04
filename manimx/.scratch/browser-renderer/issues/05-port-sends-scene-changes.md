# 05: The views draw the slides themselves

**What to build:** When a view's browser has WebGPU, the port sends it scene changes instead of JPEG pictures, and the audience view, the presenter view (current and next slide) and the Player draw them with the browser renderer. A browser without WebGPU keeps getting pictures, as now.

- A view says which it wants when it connects; the port keeps one Update stream per slide visit (a new visit, a back, a reload start it with a Reset).
- Hit-testing widgets stays in the port (pointer fractions, as now).

**Blocked by:** 04

**Status:** ready-for-agent

- [ ] Presenting the lazy lists deck and Pong in Chromium draws in the page at 60 fps at full screen size, sharp on a HiDPI screen
- [ ] Back, reload, the Player's pause and seek work with the stream
- [ ] Without WebGPU the views fall back to pictures
