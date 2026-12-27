"""How hard each page is to read, from the picture alone.

Finds the pages worth testing a change on. Nothing is read or sent anywhere:
the report holds file names, page numbers, counts and timings.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.config.schemas import TorusConfig
from torus.core.errors import EvalError
from torus.core.models import Page
from torus.ingest import ingest
from torus.preprocess import (
    apply_blank_detect,
    apply_orientation,
    apply_page_quality,
    count_text_like_components,
    detect_orientation,
)
from torus.preprocess.comb_lines import remove_comb_lines
from torus.preprocess.geometry import correct_geometry

_ENOUGH_LETTERS = 20  # fewer is a note or the back of a page, not a form
_WORKERS = 3  # each may start a Tesseract process


@dataclass(frozen=True)
class PageFacts:
    file: Path
    page: int
    scan_dpi: int | None
    two_tone: bool
    turned: int
    quality: float
    blank: bool
    letters: int
    box_rows: int
    seconds: float


def check_pages(path: Path, config: TorusConfig) -> list[PageFacts]:
    files = [path] if path.is_file() else sorted(path.glob("*.pdf"))
    if not files:
        raise EvalError("no PDF found")
    words = tuple(
        cue for page_type in config.page_types.page_types for cue in page_type.text_cues
    )
    facts: list[PageFacts] = []
    with ThreadPoolExecutor(_WORKERS) as pool:
        for file in files:
            pages = ingest(file, pipeline=config.pipeline).document.pages
            facts += pool.map(
                lambda page, f=file: _facts(f, page, config, words), pages
            )
    return facts


def _facts(
    file: Path, page: Page, config: TorusConfig, words: tuple[str, ...]
) -> PageFacts:
    pre = config.pipeline.preprocess
    started = time.perf_counter()
    turned = detect_orientation(page.image, pre.orientation, vocabulary=words)
    apply_orientation(page, turned)
    correct_geometry(page, pre)
    # Noise removal is left out: it is slow and would hide how poor the scan is.
    apply_page_quality(page, pre.page_quality)
    apply_blank_detect(page, pre.blank_detect)
    boxes = remove_comb_lines(page.image, pre.comb_lines)[1]
    return PageFacts(
        file=file,
        page=page.index + 1,
        scan_dpi=page.scan_dpi,
        two_tone=page.two_tone,
        turned=page.orientation,
        quality=page.quality_score if page.quality_score is not None else 1.0,
        blank=page.blank,
        letters=count_text_like_components(
            np.asarray(page.image.convert("L")), pre.blank_detect
        ),
        box_rows=boxes.combs,
        seconds=time.perf_counter() - started,
    )


def worst_pages(facts: Sequence[PageFacts], count: int) -> list[PageFacts]:
    """Poorest scans first; forms with boxes before other pages of like quality."""
    usable = [f for f in facts if not f.blank and f.letters >= _ENOUGH_LETTERS]
    return sorted(usable, key=lambda f: (round(f.quality, 1), -f.box_rows))[:count]


def save_pages(pages: Sequence[PageFacts], folder: Path) -> int:
    import pymupdf

    folder.mkdir(parents=True, exist_ok=True)
    for item in pages:
        target = folder / f"{item.file.stem}_page{item.page}.pdf"
        with (
            pymupdf.open(item.file) as source,  # type: ignore[no-untyped-call]
            pymupdf.open() as single,  # type: ignore[no-untyped-call]
        ):
            single.insert_pdf(source, from_page=item.page - 1, to_page=item.page - 1)
            single.save(target)
    return len(pages)


def format_facts(facts: Sequence[PageFacts], worst: Sequence[PageFacts]) -> str:
    lines = ["file | page | dpi | b/w | turned | quality | letters | box rows"]
    lines += [
        f"{f.file.stem} | {f.page} | {f.scan_dpi or '-'} | "
        f"{'yes' if f.two_tone else 'no'} | {f.turned} | "
        f"{'blank' if f.blank else format(f.quality, '.2f')} | "
        f"{f.letters} | {f.box_rows}"
        for f in facts
    ]
    lines.append(
        f"{len(facts)} pages; {sum(f.box_rows > 0 for f in facts)} with character "
        f"boxes ({sum(f.box_rows for f in facts)} rows); "
        f"{sum(f.seconds for f in facts) / max(1, len(facts)):.1f}s per page"
    )
    lines += [f"worst: {f.file.stem} page {f.page}" for f in worst]
    return "\n".join(lines)
