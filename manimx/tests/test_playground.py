"""The playground's folder (apps/playground.py): the editor page, marked to
run alone, with everything it loads next to it."""

from __future__ import annotations

import json
import re
import zipfile
from importlib import resources
from pathlib import Path

import pytest

from manimx.apps.playground import HOST_MARK, export_playground

PACKAGE = Path(str(resources.files("manimx").joinpath("views", "pkg")))
PROJECT = Path(__file__).parent / "projects" / "example-project"


@pytest.mark.skipif(not (PACKAGE / "_core_bg.wasm").exists(), reason="the browser renderer is not built (core/README.md)")
def test_the_folder_holds_the_editor_running_alone(tmp_path) -> None:
    wheel = tmp_path / "manimx-0-cp311-abi3-pyemscripten_2026_0_wasm32.whl"
    wheel.write_bytes(b"wheel")
    site = export_playground(tmp_path / "site", wheel, PROJECT)
    page = (site / "index.html").read_text()
    assert HOST_MARK in page and 'src="app.js?v=' in page
    for name in ("app.js", "host.js", "stores.js", "codeview.js", "drawing.js", "style.css", "pkg/_core.js", "pkg/_core_bg.wasm", ".nojekyll"):
        assert (site / name).exists(), name
    assert not (site / "playground.html").exists()
    assert json.loads((site / "editor.json").read_text()) == {"wheels": [wheel.name]}
    names = zipfile.ZipFile(site / "example.zip").namelist()
    assert "manimx.json" in names and not any(name.startswith(".") for name in names)
    # Every file the page asks for by a path of its own is relative: the site works under any folder.
    assert not re.search(r'(src|href)="/', page)


def test_a_build_names_its_files_anew_for_the_browser() -> None:
    from manimx.apps.playground import versioned

    text = 'import { a } from "./host.js";\n<script src="app.js"></script>\nimport("./pkg/_core.js")\nfetch("/api/files")'
    assert versioned(text, "b1") == 'import { a } from "./host.js?v=b1";\n<script src="app.js?v=b1"></script>\nimport("./pkg/_core.js?v=b1")\nfetch("/api/files")'
