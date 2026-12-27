"""Documentation and configuration must describe the program that runs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from torus.cli import build_parser
from torus.config import load_config
from torus.core import remote_llm
from torus.readers.general_vlm.local_vlm import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[2]


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.fixture
def config(tmp_path: Path):  # type: ignore[no-untyped-def]
    """The tracked settings only, without this machine's local.yaml."""
    import shutil

    folder = tmp_path / "config"
    shutil.copytree(
        ROOT / "config", folder, ignore=shutil.ignore_patterns("local.y*ml")
    )
    return load_config(folder)


def test_one_local_model_name_everywhere(config) -> None:  # type: ignore[no-untyped-def]
    reader = config.readers.get(config.pipeline.layout.vision_localization.reader_name)
    names = {
        reader.model,
        config.pipeline.classify.vlm.model,
        config.pipeline.mapping.model,
        DEFAULT_MODEL,
    }
    assert len(names) == 1
    assert f"The local model is `{names.pop()}`" in " ".join(
        _text("docs/SETUP.md").split()
    )


def test_documents_name_the_reading_mode_in_use(config) -> None:  # type: ignore[no-untyped-def]
    mode = config.pipeline.layout.vision_localization.mode
    assert f"The configured mode is `{mode}`" in _text("docs/SETUP.md")


def test_documents_do_not_promise_that_pages_stay_here() -> None:
    for name in ("README.md", "docs/SETUP.md"):
        text = " ".join(_text(name).split())
        assert "is not sent to an external service" not in text
        assert "TORUS_REMOTE_LLM_URL" in text
    limit = f"(default {remote_llm.DEFAULT_TIMEOUT_S:.0f})"
    assert remote_llm.TIMEOUT_ENV in _text("docs/SETUP.md")
    assert limit in _text("docs/SETUP.md")


def test_documents_say_when_a_value_is_confirmed(config) -> None:  # type: ignore[no-untyped-def]
    state = "on" if config.pipeline.confidence.confirm_by_rule else "off"
    assert f"`confidence.confirm_by_rule` (currently {state})" in _text("docs/SETUP.md")


def test_documented_run_options_exist() -> None:
    known = build_parser().parse_args(
        ["run", "x", "--template", "deb_v1", "--out", "y", "--resume", "--save-images"]
    )
    assert known.resume and known.save_images
    settings = _text("config/pipeline.yaml")
    for name in re.findall(
        r"`(skip_empty_pieces|close_ups|max_concurrent_requests)`",
        _text("docs/TESTING.md"),
    ):
        assert f"{name}:" in settings
