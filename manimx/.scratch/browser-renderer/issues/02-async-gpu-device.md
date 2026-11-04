# 02: The GPU device opens without blocking

**What to build:** Opening the GPU (adapter, device, error scopes) is async at its core; the native build blocks on it as today (pollster), and the browser build awaits it. A web page cannot block, which is why the core cannot run in a page as it is (ticket 24 of live-runtime).

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] `cargo check --no-default-features --target wasm32-unknown-unknown` passes for `gpu/`, `render/`, `composite/`
- [ ] Native rendering unchanged (the full suite passes)
