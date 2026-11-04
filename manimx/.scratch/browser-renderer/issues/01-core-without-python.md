# 01: The renderer builds without Python

**What to build:** The core's renderer parts (`world/`, `render/`, `composite/`, `gpu/`, `robjects/` values) build as a plain Rust library with no pyo3 or numpy, so they can be compiled for the browser. The Python module stays exactly as it is.

- A cargo feature `python` (on by default) holds `python/`, the `#[pymodule]` and the pyo3/numpy dependencies.
- `cargo build --no-default-features` builds; `maturin develop` still builds `manimx._core` unchanged.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] `cargo check --no-default-features` passes on the host
- [ ] The full Python test suite passes unchanged
