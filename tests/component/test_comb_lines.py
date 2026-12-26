"""Character-box removal, low-resolution scans and gated repair steps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw
from tests.fixtures.synth import generate_faded
from tests.fixtures.synth.fonts import load_printed_font

from torus.config import load_config
from torus.config.schemas import (
    CombLinesConfig,
    ContrastNormConfig,
    DenoiseConfig,
    IngestConfig,
    LevelsConfig,
    QualityRepairConfig,
    ScanEdgeConfig,
    StrokeThickenConfig,
)
from torus.ingest.pdf import load_pdf_pages
from torus.preprocess import repair_image
from torus.preprocess.comb_lines import _find_walls, remove_comb_lines
from torus.preprocess.quality_repair import stretch_levels

WIDTH, PITCH, LEFT, BASE = 2480, 42, 400, 300


def _page(*, comb: bool, text: str = "") -> Image.Image:
    page = Image.new("RGB", (WIDTH, 600), "white")
    draw = ImageDraw.Draw(page)
    if comb:
        draw.line((LEFT, BASE, LEFT + 12 * PITCH, BASE), fill="black", width=4)
        for cell in range(13):
            x = LEFT + cell * PITCH
            draw.line((x, BASE - 34, x, BASE), fill="black", width=4)
    for cell, char in enumerate(text):
        x = LEFT + cell * PITCH + PITCH // 2
        draw.text(
            (x, BASE - 6), char, fill="black", font=load_printed_font(26), anchor="ms"
        )
    return page


def _dark(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L")) < 128


def test_walls_go_and_characters_stay() -> None:
    cleaned, result = remove_comb_lines(_page(comb=True, text="AB3XK"))
    letters = _dark(_page(comb=False, text="AB3XK"))
    left = _dark(cleaned)
    assert result.combs == 1 and result.walls == 13
    assert (left & letters).sum() >= 0.97 * letters.sum()
    assert (left & ~letters).sum() <= 0.02 * _dark(_page(comb=True)).sum()


def test_page_without_combs_is_unchanged() -> None:
    page = Image.new("RGB", (WIDTH, 700), "white")
    draw = ImageDraw.Draw(page)
    draw.text(
        (200, 100),
        "Mobile minimum illumination Financed",
        "black",
        load_printed_font(40),
    )
    draw.line((200, 250, 1500, 250), fill="black", width=4)  # plain answer line
    for x in range(200, 2001, 300):  # wide table
        draw.line((x, 400, x, 600), fill="black", width=4)
    for y in (400, 500, 600):
        draw.line((200, y, 2000, y), fill="black", width=4)
    cleaned, result = remove_comb_lines(page)
    assert result.combs == 0
    assert np.array_equal(np.asarray(cleaned), np.asarray(page))


def test_small_images_are_left_alone() -> None:
    page = _page(comb=True).resize((400, 97))
    assert remove_comb_lines(page, CombLinesConfig())[1].combs == 0


def test_coarse_scan_is_enlarged_smoothly_at_the_same_size(tmp_path: Path) -> None:
    scan = Image.new("RGB", (620, 877), "white")
    ImageDraw.Draw(scan).line((50, 50, 570, 800), fill="black", width=3)
    source = tmp_path / "scan.png"
    scan.save(source)
    doc = pymupdf.open()
    doc.new_page(width=595.2, height=841.92).insert_image(
        pymupdf.Rect(0, 0, 595.2, 841.92), filename=str(source)
    )
    doc.save(tmp_path / "scan.pdf")
    doc.close()
    pages, _ = load_pdf_pages(
        tmp_path / "scan.pdf", dpi=300, ingest_config=IngestConfig()
    )
    assert pages[0].image.size == (2480, 3508)
    # Block enlargement leaves only the scan's own two colours; smoothing adds greys.
    assert len(np.unique(np.asarray(pages[0].image.convert("L")))) > 50


def test_shipped_config_repairs_faded_pages_but_not_dark_ones() -> None:
    cfg = load_config().pipeline.preprocess.quality_repair

    def applied(image: Image.Image) -> set[str]:
        return {s.name for s in repair_image(image, cfg)[1].steps if s.applied}

    assert "contrast_norm" in applied(generate_faded(seed=202, strength=0.75).image)
    assert "contrast_norm" not in applied(_page(comb=True, text="AB3XK"))


def test_two_box_groups_go_only_beside_a_real_comb() -> None:
    def with_group(page: Image.Image) -> Image.Image:
        draw = ImageDraw.Draw(page)
        draw.line((1500, BASE, 1500 + 2 * PITCH, BASE), fill="black", width=4)
        for cell in range(3):
            x = 1500 + cell * PITCH
            draw.line((x, BASE - 34, x, BASE), fill="black", width=4)
        return page

    assert remove_comb_lines(with_group(_page(comb=False)))[1].combs == 0
    cleaned, result = remove_comb_lines(with_group(_page(comb=True)))
    assert result.combs == 2
    assert not _dark(cleaned)[:, 1480:1620].any()


def test_levels_darken_ink_and_whiten_paper() -> None:
    page = Image.new("RGB", (400, 200), (225, 225, 225))
    ImageDraw.Draw(page).rectangle((50, 80, 350, 100), fill=(90, 90, 90))
    out = np.asarray(stretch_levels(page, LevelsConfig()).convert("L"))
    assert out[90, 200] == 0 and out[10, 10] == 255
    blank = Image.new("RGB", (400, 200), (225, 225, 225))
    assert np.asarray(stretch_levels(blank, LevelsConfig())).min() == 255


def test_black_scanner_edge_goes_but_printed_banner_stays() -> None:
    page = Image.new("RGB", (1000, 800), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 300, 60, 799), fill="black")
    draw.rectangle((0, 0, 999, 90), fill="black")
    draw.text((300, 20), "APPLICATION FORM", "white", load_printed_font(48))
    draw.rectangle((500, 400, 600, 500), fill="black")  # not at the edge
    cfg = QualityRepairConfig(
        scan_edge=ScanEdgeConfig(enabled=True),
        denoise=DenoiseConfig(enabled=False),
        contrast_norm=ContrastNormConfig(enabled=False),
        stroke_thicken=StrokeThickenConfig(enabled=False),
    )
    out = np.asarray(repair_image(page, cfg)[0].convert("L"))
    assert out[320:, :60].min() == 255
    assert out[10, 10] == 0 and out[450, 550] == 0


def test_wall_positions_never_round_past_the_end_of_a_ruling() -> None:
    # Regression: at this page width, a 784 px ruling put a wall at index 784.
    cfg = load_config().pipeline.preprocess.comb_lines
    width = 2480
    pitches = (width * cfg.min_pitch_ratio, width * cfg.max_pitch_ratio)
    for length in range(774, 795):
        ink = np.zeros((200, length), dtype=bool)
        ink[150:153] = True
        xs = np.arange(length)
        assert _find_walls(ink, xs, np.full(length, 150), pitches, cfg) is None
