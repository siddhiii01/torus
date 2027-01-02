"""An empty page is found before cleaning; any doubt means the usual way."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import pytest
from PIL import Image, ImageDraw
from tests.fixtures.synth import SynthPage
from tests.integration.test_run_end_to_end import (  # noqa: F401
    FakeReaders,
    _vision_ctx,
    page_png,
)

from torus.core.models import FieldLocalizationBatch, Page, PageTypePrediction
from torus.service import run
from torus.service.run import run_files

EMPTY, FAINT, WRITTEN = 0, 1, 2


def _pages() -> list[Image.Image]:
    """Empty with a few specks; faint writing; normal writing."""
    sheets = [Image.new("RGB", (1240, 1754), (245, 245, 245)) for _ in range(3)]
    specks = ImageDraw.Draw(sheets[EMPTY])
    for x, y in ((200, 300), (900, 700), (500, 1500)):
        specks.ellipse((x, y, x + 9, y + 9), fill=(40, 40, 40))
    for index, ink in ((FAINT, 220), (WRITTEN, 20)):
        draw = ImageDraw.Draw(sheets[index])
        for y in range(200, 800, 60):
            for x in range(200, 900, 24):
                draw.rectangle((x, y, x + 12, y + 20), fill=(ink, ink, ink))
    return sheets


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("model_says_blank", [True, False])
def test_only_a_page_both_checks_call_empty_is_not_cleaned(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    early: bool,
    model_says_blank: bool,
) -> None:
    _, page = page_png
    path = tmp_path / "three.pdf"
    first, *others = _pages()
    first.save(path, save_all=True, append_images=others)
    lock = Lock()
    cleaned: list[int] = []
    asked: list[int] = []
    read: list[int] = []

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
            with lock:
                read.append(kwargs["page_index"])
            return FieldLocalizationBatch(fields=[], texts=[])

    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    blank_type = ctx.config.page_types.multi_person.blank_page_type
    usual = next(t for t in ctx.config.page_types.ids() if t != blank_type)

    class Classifier:
        name = "fake"

        def classify(self, one: Page) -> PageTypePrediction:
            with lock:
                asked.append(one.index)
            blank = one.index == EMPTY and model_says_blank
            return PageTypePrediction(
                page_type=blank_type if blank else usual, confidence=0.95
            )

    def clean(one: Page) -> None:
        with lock:
            cleaned.append(one.index)

    monkeypatch.setattr(run, "_page_cleaner", lambda _config: clean)
    ctx.classifier = Classifier()
    pre = ctx.config.pipeline.preprocess
    blank = pre.blank_detect.model_copy(
        update={"before_cleaning_contrast": 12 if early else None}
    )
    pre = pre.model_copy(update={"blank_detect": blank})
    pipeline = ctx.config.pipeline.model_copy(update={"preprocess": pre})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline})
    run_files([path], ctx)

    skipped = early and model_says_blank
    # Faint and normal writing are always cleaned and read.
    assert sorted(cleaned) == ([FAINT, WRITTEN] if skipped else [0, 1, 2])
    assert sorted(read) == ([FAINT, WRITTEN] if model_says_blank else [0, 1, 2])
    # Only when the model disagrees is the page asked about once more, clean.
    assert asked.count(EMPTY) == (2 if early and not model_says_blank else 1)
    assert asked.count(FAINT) == asked.count(WRITTEN) == 1
