# greenlet in Pyodide

Question: can manimx suspend a plain `construct()` mid-execution with `greenlet` in the browser (Pyodide), as it does natively?

Researched 2026-11-02.

## 1. Is greenlet in Pyodide's package list?

No. The current package list (Pyodide 314.0.7) has no `greenlet` entry: it runs straight from `google-crc32c` to `h11`.
Source: https://pyodide.org/en/stable/usage/packages-in-pyodide.html

The Pyodide changelog, versions 0.19 through 314.0.6, never mentions greenlet (the last ~26k characters, covering versions older than 0.19, were not read).
Source: https://pyodide.org/en/314.0.6/_sources/project/changelog.md

On the Anaconda forum, Anaconda Code is Pyodide-based. Asked for greenlet there, the answer was that it is a C extension that may need interpreter changes, and it pointed to Wasmer rather than Pyodide.
Source: https://forum.anaconda.com/t/greenlet-module-in-anaconda-code/80780 (a forum thread, not a primary source; it is listed only as a lead)

I found no python-greenlet issue or changelog entry that adds Emscripten or WASM support. greenlet switches stacks with per-platform assembly, and no wasm32 backend exists.
Source: https://github.com/python-greenlet/greenlet

## 2. Does stack switching work in WASM at all?

- Core WASM has no native stack switching. The **Stack Switching proposal** is not shipped in browsers. Wasmer's post, dated 2026-02-04, says "browsers don't yet support" it.
  Source: https://wasmer.io/posts/greenlet-support-python-wasm
- **JSPI** (JavaScript Promise Integration) reached stage 4 on 2025-04-08. It suspends a WASM stack only at a boundary where a JS Promise is awaited. It is not a general coroutine primitive.
  Source: https://blog.pyodide.org/posts/jspi/
- **Wasmer 7.0** runs greenlet natively in WASM, including in the browser. It adds WASIX continuation syscalls and a JSPI-inspired workaround, and replaces greenlet's assembly with them. This is Wasmer's runtime, not Pyodide/Emscripten. Its Rust async API is behind the `experimental_async` flag and is described as "highly likely to change".
  Source: https://wasmer.io/posts/greenlet-support-python-wasm

### JSPI browser support (caniuse, read 2026-11-02)

| Browser | JSPI since |
|---|---|
| Chrome / Edge | 137 |
| Firefox | 153 |
| Safari (macOS / iOS) | 27 |
| Chrome Android | 156 |
| Firefox Android | 159 |
| Opera Mobile | not supported |

Global usage: about 73%.
Source: https://caniuse.com/wf-wasm-jspi

## 3. What Pyodide offers instead: JSPI-based `run_sync`

Pyodide's stack switching is built on JSPI. The changelog shows how it developed:

| Version | Change |
|---|---|
| 0.25 | experimental |
| 0.26 | "ready for real-world use", with leak fixes |
| 0.26.2 | adds `can_run_sync` |
| 0.27.1 | faster switching based on wasm-gc |
| 0.27.7 | `run_until_complete` blocks through stack switching |
| 0.28 | `time.sleep()` stack-switches |
| 314.0.0 | fixes a stack-memory leak |
| 314.0.5 | fixes thread state, `contextvars` and `threading.local()` around `run_sync` |
| 314.0.6 | fixes `settrace`/`setprofile` and a signal-handling regression |

Sources: https://pyodide.org/en/314.0.6/_sources/project/changelog.md, https://blog.pyodide.org/posts/0.26-release/

`pyodide.ffi.run_sync(awaitable)` suspends the whole Python stack, including plain synchronous frames, until a JS/asyncio awaitable resolves. It then returns the result synchronously. This is the capability manimx needs: a plain `construct()` can block on "wait for input" without being written as `async`.
Source: https://blog.pyodide.org/posts/jspi/

The blog lists these limitations:

- `run_sync` needs a JSPI-capable runtime. Check for one with `pyodide.ffi.can_run_sync()`.
- Python must be entered through a Promise-returning path: `runPythonAsync`, an async Python function, or `callPromising()`. If it is entered through `runPython` or a direct synchronous call, `run_sync` raises `RuntimeError`.
- It suspends back to the JS event loop. It cannot switch to an arbitrary other Python stack the way `greenlet.switch()` can. So it is a one-way "await from sync code", not a symmetric coroutine.

## 4. Substitutes, ranked for manimx

1. **`pyodide.ffi.run_sync` (JSPI)**: `construct()` stays a plain function. The suspend point (`wait_for_input()`) calls `run_sync(future)` in the browser and `greenlet.switch()` natively. Hide both behind one runtime interface. Requires JSPI and a Promise-returning entry point.
2. **asyncio coroutines**: these work everywhere but force `async def construct()` and `await` everywhere, which manimx wants to avoid.
3. **Generators (`yield`)**: these work everywhere with no JSPI, but have the same viral-syntax problem, and nested helpers need `yield from`.
4. **Python in a Web Worker with a synchronous wait** (`Atomics.wait` on SharedArrayBuffer): this blocks the worker thread rather than suspending it. It needs cross-origin isolation headers. It is an option if JSPI is missing. (This is general web-platform knowledge, not checked against a source here.)
5. **Wasmer instead of Pyodide**: real greenlet in the browser, but a different runtime and an experimental API.

## Answer

**greenlet itself doesn't work in Pyodide.** It is not packaged, and no wasm32 stack-switch backend exists for Emscripten. The equivalent capability **works with caveats** through JSPI-based `pyodide.ffi.run_sync`. It needs Chrome/Edge 137+, Firefox 153+, or Safari 27+, and Python must be entered through `runPythonAsync`/`callPromising`.

Recommended route for manimx: keep `construct()` plain. Put the suspend point behind one runtime interface: `greenlet.switch()` natively and `run_sync(<input future>)` under Pyodide. Drive the browser build from a Promise-returning entry point. Gate it on `can_run_sync()`, and fall back to a worker with `Atomics.wait` only if a browser without JSPI must be supported.
