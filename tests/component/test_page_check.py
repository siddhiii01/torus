"""The page checker finds hard pages without reading them."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw
from tests.fixtures.synth import generate_faded

from torus.config import load_config
from torus.eval.__main__ import main
from torus.eval.page_check import PageFacts, check_pages, save_pages, worst_pages


def _pdf(path: Path) -> Path:
    form = generate_faded(seed=1).image.convert("L").resize((1275, 1650))
    draw = ImageDraw.Draw(form)
    draw.line((200, 1500, 200 + 12 * 24, 1500), fill=0, width=2)
    for cell in range(13):
        draw.line((200 + cell * 24, 1482, 200 + cell * 24, 1500), fill=0, width=2)
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    for picture in (form, Image.new("L", (1275, 1650), 255)):
        data = io.BytesIO()
        picture.save(data, format="PNG")
        page = document.new_page(width=612, height=792)
        page.insert_image(page.rect, stream=data.getvalue())
    document.save(path)
    return path


def test_pages_are_measured_and_the_worst_saved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf = _pdf(tmp_path / "scan.pdf")
    facts = check_pages(pdf, load_config())
    assert [f.scan_dpi for f in facts] == [150, 150]
    assert [f.blank for f in facts] == [False, True]
    worst = worst_pages(facts, 5)
    assert [f.page for f in worst] == [1]
    assert save_pages(worst, tmp_path / "out") == 1
    with pymupdf.open(tmp_path / "out" / "scan_page1.pdf") as single:  # type: ignore[no-untyped-call]
        assert single.page_count == 1
    assert main(["page-check", str(tmp_path / "none")]) == 2
    assert "no PDF found" in capsys.readouterr().err


def test_poor_scans_come_first() -> None:
    def fact(page: int, quality: float, rows: int, letters: int = 900) -> PageFacts:
        return PageFacts(
            Path("a"), page, 150, False, 0, quality, False, letters, rows, 1.0
        )

    ranked = worst_pages([fact(1, 0.9, 9), fact(2, 0.3, 0), fact(3, 0.3, 4)], 3)
    assert worst_pages([fact(4, 0.1, 0, letters=7)], 3) == []
    assert [f.page for f in ranked] == [3, 2, 1]
