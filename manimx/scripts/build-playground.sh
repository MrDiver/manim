#!/usr/bin/env bash
# The playground as a static web page (ADR-0003, step 4): the editor
# (manimx/views) running alone, manimx built for Pyodide without the
# renderer, the browser renderer (WebAssembly) and an example project,
# into one folder (manimx/apps/playground.py). Put the folder on any
# static host, GitHub Pages included.
#
# Usage: manimx/scripts/build-playground.sh [folder] [example project]
#        (defaults: playground/ and manimx/example-project)
#
# Needs, once:
#   uv tool install --python 3.14 pyodide-cli --with pyodide-build
#   pyodide xbuildenv install 314.0.7 && pyodide xbuildenv install-emscripten
#   rustup target add wasm32-unknown-emscripten wasm32-unknown-unknown
#   cargo install wasm-pack
# Typst (the typst package, a Rust extension) is built for Pyodide too,
# once, from its source release, into ~/.cache/manimx/pyodide-wheels.
# Then serve the folder (python -m http.server -d playground) and open it in
# a browser with WebGPU.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="$(realpath -m "${1:-playground}")"
example="$(realpath "${2:-$here/example-project}")"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

need() { command -v "$1" >/dev/null || { echo "missing: $1 ($2)"; exit 1; }; }
need pyodide "uv tool install --python 3.14 pyodide-cli --with pyodide-build"
need wasm-pack "cargo install wasm-pack"

cd "$here/core"
wasm-pack build --release --target web --out-dir ../manimx/views/pkg --no-typescript . -- --no-default-features --features web
cd "$here"
MATURIN_PEP517_ARGS="--no-default-features --features python,pyo3/extension-module" pyodide build --outdir "$build" .
wheel="$(ls "$build"/manimx-*-pyemscripten_*_wasm32.whl | head -1)"

typst_version="$(uv run --project "$here" python -c 'import importlib.metadata as m; print(m.version("typst"))')"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/manimx/pyodide-wheels"
typst="$(ls "$cache"/typst-"$typst_version"-*-pyemscripten_*_wasm32.whl 2>/dev/null | head -1 || true)"
if [ -z "$typst" ]; then
  mkdir -p "$cache" "$build/typst"
  uv run --no-project --with pip python -m pip download --no-binary :all: --no-deps "typst==$typst_version" -d "$build/typst" -q
  tar xzf "$build"/typst/typst-*.tar.gz -C "$build/typst"
  (cd "$build"/typst/typst-"$typst_version" && pyodide build --outdir "$cache" .)
  typst="$(ls "$cache"/typst-"$typst_version"-*-pyemscripten_*_wasm32.whl | head -1)"
fi
python -c "from manimx.apps.playground import export_playground; print(export_playground('$out', ['$wheel', '$typst'], '$example'))"
