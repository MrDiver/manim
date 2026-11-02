Type: research
Status: resolved
Blocked by: 

## Question

Does greenlet run under Pyodide (WASM), so that the browser app can suspend `construct()` the same way the local app does? If it does not, what is the closest substitute? Only the browser app (roadmap step 6) depends on this.

## Answer

greenlet itself does not run under Pyodide; it is not in Pyodide 314.0.7's package list. The same pause-a-plain-function behaviour works with caveats through `pyodide.ffi.run_sync`, built on JSPI (Chrome/Edge 137+, Firefox 153+, Safari 27+, about 73% of users). It can only wait on a JS promise, and Python has to be entered through `runPythonAsync` or `callPromising`. For manimx this means `construct()` stays plain behind one suspend point with two adapters: `greenlet.switch()` in the local app and `run_sync` in the browser app, chosen with `can_run_sync()`. Report: [research/greenlet-in-pyodide.md](../research/greenlet-in-pyodide.md)
