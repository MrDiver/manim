"""Creating projects and scenes: the file work behind ``manimx new`` and
``manimx generate``, separate from how it is shown.

Every operation returns the list of :class:`Change` it made, so the CLI
can print ``CREATE``/``UPDATE`` lines like the Angular CLI does, and tests
can check them.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from pathlib import Path

import manimx

from ..project import PROJECT_FILE, SCHEMA_FILE, Project, ProjectError
from ..settings import OutputSettings, Settings
from . import templates


@dataclass(frozen=True)
class Change:
    action: str  # "create", "update" or "delete"
    path: Path
    note: str = ""


@dataclass(frozen=True)
class SceneName:
    """The names derived from what the user typed (``title-card``)."""

    cls: str  # TitleCard
    module: str  # title_card

    @classmethod
    def parse(cls, text: str) -> SceneName:
        words = [word for word in re.split(r"[^0-9A-Za-z]+|(?<=[a-z0-9])(?=[A-Z])", text.strip()) if word]
        if not words or not words[0][0].isalpha():
            raise ProjectError(f"{text!r} is not a usable scene name", hint="use letters, digits and dashes, starting with a letter, e.g. title-card")
        name = cls("".join(word[:1].upper() + word[1:] for word in words), "_".join(word.lower() for word in words))
        if keyword.iskeyword(name.module):
            raise ProjectError(f"{text!r} is a Python keyword", hint="pick another name")
        return name


RESOLUTIONS = {
    "1080p": (1920, 1080, 60),
    "720p": (1280, 720, 30),
    "4k": (3840, 2160, 60),
}


def manimx_source() -> str | None:
    """Path of the manimx checkout this CLI runs from, if it is one (then new
    projects depend on it by path, since manimx is not published yet)."""
    root = Path(manimx.__file__).resolve().parent.parent
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and 'name = "manimx"' in pyproject.read_text(encoding="utf-8"):
        return str(root)
    return None


def create_project(
    directory: Path,
    name: str,
    example: bool = True,
    output: OutputSettings | None = None,
    source: str | None = None,
) -> tuple[Project, list[Change]]:
    """A new project in ``directory`` (which must not exist or be empty)."""
    if directory.exists() and any(directory.iterdir()):
        raise ProjectError(f"{directory} already exists and is not empty", hint="pick another name or an empty folder")
    package = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not package:
        raise ProjectError(f"{name!r} is not a usable project name", hint="use letters, digits and dashes")
    changes: list[Change] = []

    def write(relative: str, text: str, note: str = "") -> None:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        changes.append(Change("create", path, note))

    directory.mkdir(parents=True, exist_ok=True)
    source = manimx_source() if source is None else source
    sources = templates.UV_SOURCES.format(path=source) if source else ""
    write("pyproject.toml", templates.PYPROJECT.format(package=package, sources=sources))
    write("README.md", templates.README.format(name=name))
    write(".gitignore", templates.GITIGNORE)
    write("scenes/__init__.py", templates.SCENES_INIT)
    write("assets/.gitkeep", "")
    project = Project(directory.resolve(), name, settings=Settings(output=output or OutputSettings()))
    project.save()
    changes[:0] = [Change("create", directory / PROJECT_FILE), Change("create", directory / SCHEMA_FILE, "lets editors check manimx.json")]
    if example:
        for scene, kind in (("intro", "animation"), ("bounce", "simulation")):
            changes += [change for change in generate_scene(project, scene, kind) if change.action == "create"]
    return project, changes


def generate_scene(project: Project, text: str, kind: str = "animation", on_timeline: bool = True) -> list[Change]:
    """Write a scene module and register it in ``manimx.json`` (appended
    to the timeline)."""
    if kind not in templates.KINDS and kind != "document":
        raise ProjectError(f"unknown scene kind {kind!r}", hint=f"use one of: {', '.join([*templates.KINDS, 'document'])}")
    name = SceneName.parse(text)
    if kind == "document":
        return _generate_document(project, name, on_timeline)
    path = project.root / "scenes" / f"{name.module}.py"
    if path.exists():
        raise ProjectError(f"{path.relative_to(project.root)} already exists", hint="pick another name")
    project.add_scene(name.cls, f"scenes.{name.module}", name.cls, on_timeline)  # raises on duplicates
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(templates.KINDS[kind].format(cls=name.cls), encoding="utf-8")
    init = path.parent / "__init__.py"
    created_init = not init.exists()
    if created_init:
        init.write_text(templates.SCENES_INIT, encoding="utf-8")
    project.save()
    note = f"registered {name.cls}" + (", appended to the timeline" if on_timeline else "")
    return [
        Change("create", path, f"{name.cls} ({kind})"),
        *([Change("create", init)] if created_init else []),
        Change("update", project.root / PROJECT_FILE, note),
    ]


def _generate_document(project: Project, name: SceneName, on_timeline: bool) -> list[Change]:
    """A scene document (manimx.sources.document) with one node, registered
    like a code scene: set its keys in the dope sheet (manimx keys)."""
    from ..sources.document import DOCUMENT_SUFFIX, NodeSpec, SceneDocument

    relative = f"scenes/{name.module}{DOCUMENT_SUFFIX}"
    path = project.root / relative
    if path.exists():
        raise ProjectError(f"{relative} already exists", hint="pick another name")
    project.add_scene(name.cls, "", name.cls, on_timeline, document=relative)  # raises on duplicates
    path.parent.mkdir(parents=True, exist_ok=True)
    SceneDocument(name.cls, 3.0, [NodeSpec("box", "Square", {"side_length": 2, "fill_opacity": 1.0})]).save(path)
    project.save()
    note = f"registered {name.cls}" + (", appended to the timeline" if on_timeline else "")
    return [Change("create", path, f"{name.cls} (scene document)"), Change("update", project.root / PROJECT_FILE, note)]


def generate_presentation(project: Project, text: str) -> list[Change]:
    """Write a presentation module whose slides are the project's scenes in
    timeline order, and register it in ``manimx.json`` (not on the timeline)."""
    name = SceneName.parse(text)
    path = project.root / "scenes" / f"{name.module}.py"
    if path.exists():
        raise ProjectError(f"{path.relative_to(project.root)} already exists", hint="pick another name")
    project.add_presentation(name.cls, f"scenes.{name.module}", name.cls)  # raises on duplicates
    slides = list(dict.fromkeys(clip.scene for clip in project.timeline if clip.scene in project.scenes)) or list(project.scenes)
    entries = [project.scenes[slide] for slide in slides]
    imports = "".join(
        f'{entry.cls} = SceneDocument.load(Path(__file__).parent.parent / "{entry.document}").scene_class()\n' if entry.document else f"from {entry.module} import {entry.cls}\n"
        for entry in entries
    )
    if any(entry.document for entry in entries):
        imports = "from pathlib import Path\n\nfrom manimx.sources import SceneDocument\n" + imports
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(templates.PRESENTATION.format(cls=name.cls, imports=imports, slides=", ".join(f"{entry.cls}()" for entry in entries)), encoding="utf-8")
    project.save()
    return [
        Change("create", path, f"{name.cls} (presentation of {', '.join(slides) or 'no slides yet'})"),
        Change("update", project.root / PROJECT_FILE, f"registered {name.cls}"),
    ]


def remove_scene(project: Project, name: str, delete_file: bool = False) -> list[Change]:
    entry = project.remove_scene(name)
    changes = []
    if delete_file:
        path = project.root / Path(*entry.module.split(".")).with_suffix(".py")
        if path.exists():
            path.unlink()
            changes.append(Change("delete", path))
    project.save()
    return [*changes, Change("update", project.root / PROJECT_FILE, f"removed {name}")]
