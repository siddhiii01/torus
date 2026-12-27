"""A stopped run goes on without sending pages again."""

from __future__ import annotations

from pathlib import Path

from tests.fixtures.synth import SynthPage
from tests.integration.test_run_end_to_end import (  # noqa: F401
    FakeReaders,
    _vision_ctx,
    page_png,
)

from torus.cli import _with_second_look
from torus.core.models import BBox, FieldLocalizationBatch, TranscribedText
from torus.readers.general_vlm.second_look import READ, SecondAnswer
from torus.readers.general_vlm.transcription import locate_texts
from torus.service.readings import SavedReadings
from torus.service.run import run_files


def test_saved_pages_are_not_sent_again(
    page_png: tuple[Path, SynthPage],  # noqa: F811
) -> None:
    path, page = page_png
    calls: list[int] = []

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(kwargs["page_index"])
            spec = next(f for f in fields if f.key == "mobile_no")
            text = TranscribedText(
                label=spec.synonyms[0] if spec.synonyms else spec.excel_header,
                value="9876543210",
                piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
            )
            return FieldLocalizationBatch(
                fields=locate_texts([text], fields, page_index=0), texts=[text]
            )

    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    progress: list[SavedReadings] = []
    ctx.on_progress = progress.append
    first = run_files([path], ctx).results[0]
    assert len(calls) == 1 and len(progress) == 1

    ctx.resume = progress[0]
    again = run_files([path], ctx).results[0]
    assert len(calls) == 1  # nothing was sent the second time
    assert [{k: v.value for k, v in row.items()} for row in again.rows] == [
        {k: v.value for k, v in row.items()} for row in first.rows
    ]

    ctx.resume = progress[0].model_copy(update={"config_hash": "other settings"})
    run_files([path], ctx)
    assert len(calls) == 2  # changed settings: read again


def test_a_second_look_reaches_the_workbook(
    page_png: tuple[Path, SynthPage],  # noqa: F811
) -> None:
    path, page = page_png
    asked: list[int] = []

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
            spec = next(f for f in fields if f.key == "mobile_no")
            text = TranscribedText(
                label=spec.synonyms[0] if spec.synonyms else spec.excel_header,
                value="987654321",
                piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                model_confidence=0.5,
            )
            return FieldLocalizationBatch(
                fields=locate_texts([text], fields, page_index=0), texts=[text]
            )

        def look_again(self, image, questions, **kwargs):  # type: ignore[no-untyped-def]
            asked.append(len(questions))
            return [SecondAnswer(READ, "9876543210", 0.95) for _ in questions]

    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    first = run_files([path], ctx).results[0].rows[0]["mobile_no"]
    assert not asked and first.value == "987654321"  # off by default

    ctx.config = _with_second_look(ctx.config)
    second = run_files([path], ctx).results[0].rows[0]["mobile_no"]
    assert asked == [1] and second.value == "9876543210"
