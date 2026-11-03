#!/usr/bin/env bash
# The Browser app's build path (issue 24): the manimx core as a Pyodide
# wheel, so manimx.web.page.PageHost can replace StubPort in
# manimx/web/static/browser.html.
#
# Status: NOT WORKING YET. This script checks the toolchain and stops at the
# first missing piece; it never pretends to have built anything.
#
# What is missing, in order:
#  1. Toolchain: pyodide-build (pip install pyodide-build), the Emscripten SDK
#     version it pins (pyodide config get emscripten_version), and
#     `rustup target add wasm32-unknown-emscripten`.
#  2. The core's renderer: core/ renders through wgpu with pollster blocking
#     on the device. wgpu's WebGPU backend targets wasm32-unknown-unknown via
#     web-sys, not Emscripten, and a page cannot block on a GPU future.
#     The core needs a frame path that either renders through the page's
#     WebGPU from JS or hands geometry to JS (ADR-0001: "the browser app can
#     later swap in WebGPU pictures behind the same message").
#  3. Python deps in Pyodide: numpy and Pillow ship with Pyodide; the rest of
#     manimx's imports must be checked against its package list.
#
# Usage: manimx/scripts/build-browser-app.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/../core"

need() { command -v "$1" >/dev/null || { echo "missing: $1 ($2)"; exit 1; }; }
need pyodide "pip install pyodide-build"
need emcc "the Emscripten SDK version from: pyodide config get emscripten_version"
rustup target list --installed | grep -q wasm32-unknown-emscripten \
  || { echo "missing: rustup target add wasm32-unknown-emscripten"; exit 1; }

# With the toolchain present, the remaining blocker is (2) above.
pyodide build --outdir ../dist/pyodide
