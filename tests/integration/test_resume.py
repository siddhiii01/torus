"""A stopped run goes on without sending pages again."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from tests.fixtures.synth import SynthPage
from tests.integration.test_run_end_to_end import (  # noqa: F401
    FakeReaders,
    _vision_ctx,
    page_png,
)

from torus.cli import (
    _finished_readings,
    _page_numbers,
    _with_ask_fields,
    _with_second_look,
)
from torus.core.errors import ConfigError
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


def test_with_asked_fields_only_unsure_answers_get_a_second_look(
    page_png: tuple[Path, SynthPage],  # noqa: F811
) -> None:
    path, page = page_png
    asked: list[int] = []
    sure = 0.95
    number = "9876543211"

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
            text = TranscribedText(
                label="No label the template knows",
                value=number,
                piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                asked_field="mobile_no",
                model_confidence=sure,
            )
            return FieldLocalizationBatch(
                fields=locate_texts([text], fields, page_index=0), texts=[text]
            )

        def look_again(self, image, questions, **kwargs):  # type: ignore[no-untyped-def]
            asked.append(len(questions))
            return [SecondAnswer(READ, "9876543210", 0.97) for _ in questions]

    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    ctx.config = _with_second_look(_with_ask_fields(ctx.config))
    # The small template has no format checks; a mobile number has one in deb_v1.
    ctx.template = ctx.template.model_copy(
        update={
            "fields": [
                f.model_copy(update={"validators": ["indian_mobile"]})
                if f.key == "mobile_no"
                else f
                for f in ctx.template.fields
            ]
        }
    )
    first = run_files([path], ctx).results[0].rows[0]["mobile_no"]
    assert not asked and first.value == "9876543211"
    sure = 0.6
    second = run_files([path], ctx).results[0].rows[0]["mobile_no"]
    assert asked == [1] and second.value == "9876543211"  # no proof: the first stays
    number = "987654321"  # a digit short, so only the second reading can be right
    third = run_files([path], ctx).results[0].rows[0]["mobile_no"]
    assert asked == [1, 1] and third.value == "9876543210"


def test_only_the_named_pages_are_read_again(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, page = page_png
    path = tmp_path / "three.pdf"
    with Image.open(source) as image:
        sheet = image.convert("RGB")
    sheet.save(path, save_all=True, append_images=[sheet, sheet])
    calls: list[int] = []
    asked: list[int] = []
    cleaned: list[int] = []
    number = "987654321"  # too short: every page is doubtful

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(kwargs["page_index"])
            spec = next(f for f in fields if f.key == "mobile_no")
            text = TranscribedText(
                label=spec.synonyms[0] if spec.synonyms else spec.excel_header,
                value=number,
                piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                model_confidence=0.5,
            )
            return FieldLocalizationBatch(
                fields=locate_texts([text], fields, page_index=kwargs["page_index"]),
                texts=[text],
            )

        def look_again(self, image, questions, **kwargs):  # type: ignore[no-untyped-def]
            asked.append(kwargs["page_index"])
            return [SecondAnswer(READ, number, 0.95) for _ in questions]

    from torus.service import run

    clean = run.apply_page_quality
    monkeypatch.setattr(
        run,
        "apply_page_quality",
        lambda page, cfg: (cleaned.append(page.index), clean(page, cfg))[1],
    )
    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    ctx.config = _with_second_look(ctx.config)
    saved: list[SavedReadings] = []
    ctx.on_readings = saved.append
    run_files([path], ctx)
    # Pages are cleaned and read side by side, so they may finish in any order.
    assert sorted(calls) == asked == sorted(cleaned) == [0, 1, 2]

    readings_path = tmp_path / "three_readings.json"
    saved[0].save(readings_path)
    match = {
        "template_id": ctx.template.id,
        "config_hash": ctx.config.config_hash,
    }
    ctx.only_pages = _page_numbers("2")
    ctx.resume = _finished_readings(path, readings_path, ctx.only_pages, **match)
    backup = next(tmp_path.glob("three_readings.before-*.json"))
    assert SavedReadings.load(backup) == saved[0]

    for seen in (calls, asked, cleaned):
        seen.clear()
    number = "9876543210"
    run_files([path], ctx)
    assert calls == [1] and cleaned == [1] and set(asked) <= {1}
    assert [p.index for p in saved[1].pages] == [0, 1, 2]
    assert saved[1].pages[1] != saved[0].pages[1]
    assert (saved[1].pages[0], saved[1].pages[2]) == (
        saved[0].pages[0],
        saved[0].pages[2],
    )

    with pytest.raises(ConfigError, match="settings changed"):
        _finished_readings(
            path,
            readings_path,
            ctx.only_pages,
            **{**match, "config_hash": "other"},
        )
    with pytest.raises(ConfigError, match="pages 1 to 3"):
        _finished_readings(path, readings_path, _page_numbers("4"), **match)
