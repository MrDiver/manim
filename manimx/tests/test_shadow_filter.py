"""Shadow settings: what RenderConfig says (the method, the samples and
how renders share them); the shader's filter values are the renderer's
(core/src/render/settings.rs, ViewSettings::shadow_filter, tested there)."""

from __future__ import annotations

import pytest

from manimx.renderer.config import RenderConfig, ShadowMethod


def test_the_method_is_named_or_given() -> None:
    assert RenderConfig().shadow_method is ShadowMethod.PCSS
    assert RenderConfig(shadow_method="pcf").shadow_method is ShadowMethod.PCF
    with pytest.raises(ValueError):
        RenderConfig(shadow_method="blurry")


def test_projects_and_previews_use_pcf() -> None:
    from pathlib import Path

    from manimx.project import Project
    from manimx.settings import Settings

    assert Settings().effects.shadows.method == "pcf"  # pcss when asked for
    project = Project(Path("."), "demo")
    project.settings.effects.shadows.method = "pcss"
    assert project.preview_settings().effects.shadows.method == "pcf"  # previews and live views
    assert project.settings.effects.shadows.method == "pcss"  # a copy
    assert project.preview_settings().render_config().shadow_method is ShadowMethod.PCF
