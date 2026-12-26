"""``max_pages`` limits how many pages are loaded from a file."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from torus.config import load_config
from torus.config.loader import default_config_dir
from torus.config.schemas import IngestConfig
from torus.ingest.loader import ingest


@pytest.mark.parametrize("suffix", ["pdf", "tiff"])
@pytest.mark.parametrize(("limit", "expected"), [(1, 1), (9, 3), (None, 3)])
def test_page_limit(
    tmp_path: Path, suffix: str, limit: int | None, expected: int
) -> None:
    path = tmp_path / f"three.{suffix}"
    pages = [Image.new("RGB", (100, 100), c) for c in ("red", "green", "blue")]
    pages[0].save(path, save_all=True, append_images=pages[1:])
    result = ingest(path, dpi=72, ingest_config=IngestConfig(max_pages=limit))
    assert [page.index for page in result.document.pages] == list(range(expected))
    red, green, _ = result.document.pages[0].image.getpixel((50, 50))
    assert red > 200 and green < 50


def test_local_yaml_sets_page_limit(tmp_path: Path) -> None:
    root = tmp_path / "config"
    shutil.copytree(
        default_config_dir(), root, ignore=shutil.ignore_patterns("local.y*ml")
    )
    assert load_config(root).pipeline.ingest.max_pages is None
    (root / "local.yaml").write_text("max_pages: 1\n", encoding="utf-8")
    assert load_config(root).pipeline.ingest.max_pages == 1
