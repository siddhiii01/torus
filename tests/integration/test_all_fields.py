"""``--all-fields``: every label and value is written and nothing is mapped."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from PIL import Image
from tests.fixtures.synth import SynthPage
from tests.integration.test_run_end_to_end import (  # noqa: F401
    FakeReaders,
    _vision_ctx,
    page_png,
)
from ui.store import read_all_fields

from torus.cli import main
from torus.core.models import BBox, FieldLocalizationBatch, TranscribedText
from torus.output.all_fields import write_all_fields
from torus.service import run
from torus.service.readings import SavedPage, SavedReadings
from torus.service.run import run_files

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def test_run_stops_after_reading_and_hands_over_everything(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, page = page_png
    read = [
        TranscribedText(label="A label no template has", value="kept", piece=PIECE),
        TranscribedText(label="", value="a stamp", piece=PIECE),
    ]

    class Readers(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            return FieldLocalizationBatch(fields=[], texts=read)

    def no_mapping(*args: object, **kwargs: object) -> None:
        raise AssertionError("no column may be filled")

    monkeypatch.setattr(run, "build_result", no_mapping)
    saved: list[SavedReadings] = []
    lines: list[str] = []
    ctx = _vision_ctx(page, Readers(page, {"local_vlm": "general_vlm"}))
    ctx.on_readings = saved.append
    ctx.stop_after_reading = True
    report = run_files([path], ctx, progress=lines.append)
    assert report.files_ok == 1 and report.results[0].rows == []
    assert [text.value for text in saved[0].pages[0].texts] == ["kept", "a stamp"]
    assert not any("STEP 6/7" in line for line in lines)


def test_workbook_holds_every_value_as_text_in_page_order(tmp_path: Path) -> None:
    def text(label: str, value: str, sure: float | None = None) -> TranscribedText:
        return TranscribedText(
            section="S", label=label, value=value, piece=PIECE, model_confidence=sure
        )

    saved = SavedReadings(
        file_stem="a",
        document_id="d",
        template_id="t",
        page_count=2,
        owners=[],
        pages=[
            SavedPage(index=1, page_type="form", texts=[text("B", "=1+1", 0.25)]),
            SavedPage(
                index=0,
                page_type="form",
                texts=[text("A", "00123"), text("A", "00123")],
                empty=[text("Email", "")],
            ),
        ],
    )
    out = tmp_path / "a_all_fields.xlsx"
    assert write_all_fields(saved, out) == 3
    sheet = openpyxl.load_workbook(out).worksheets[0]
    assert sheet["E4"].value == "=1+1" and sheet["E4"].data_type == "s"
    read = read_all_fields(out)
    assert [(f["page"], f["value"], f["confidence"]) for f in read["fields"]] == [
        (1, "00123", None),
        (1, "00123", None),
        (2, "=1+1", 0.25),
    ]
    assert [(f["page"], f["label"]) for f in read["empty"]] == [(1, "Email")]


@pytest.mark.parametrize("other", ["--ask-fields", "--ocr-only", "--stage-funnel"])
def test_all_fields_cannot_be_mixed_with_another_way(
    tmp_path: Path, other: str
) -> None:
    source = tmp_path / "page.png"
    Image.new("RGB", (40, 40), "white").save(source)
    command = ["run", str(source), "--template", "deb_v1", "--out", str(tmp_path)]
    assert main([*command, "--all-fields", other]) == 2
    assert not list(tmp_path.glob("*.xlsx"))
