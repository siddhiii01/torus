"""Scoring saved runs against labels, and labelling in one sheet. Fake data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from torus.config import load_config
from torus.core.errors import EvalError
from torus.core.models import BBox, TranscribedText
from torus.eval.__main__ import main as eval_main
from torus.eval.from_readings import edit_distance, evaluate_readings
from torus.eval.label_sheet import import_label_sheet, write_label_sheet
from torus.ingest.hashing import file_sha256
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings

TEMPLATE = load_config().template("deb_v1")
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
GOLD = "K1234567"


def _sheet(tmp_path: Path, answers: dict[str, str], split: str = "dev") -> Path:
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir(exist_ok=True)
    (pdfs / "pack_1.pdf").write_bytes(b"%PDF fake one")
    path = write_label_sheet(TEMPLATE, tmp_path / "labels.xlsx")
    book = load_workbook(path)
    sheet = book["Labels"]
    columns = {cell.value: cell.column for cell in sheet[2]}
    for key, value in {"pdf": "pack_1.pdf", "split": split, **answers}.items():
        sheet.cell(row=3, column=columns[key], value=value)
    book.save(path)
    return path


def _import(tmp_path: Path, answers: dict[str, str], split: str = "dev") -> Path:
    data = tmp_path / "data"
    cases = import_label_sheet(
        _sheet(tmp_path, answers, split),
        TEMPLATE,
        pdf_dir=tmp_path / "pdfs",
        set_id="fake",
        data_dir=data,
    )
    assert [case.case_id for case in cases] == ["pack_1"]
    return data


def _run(tmp_path: Path, value: str | None, *, agrees: bool | None = None) -> Path:
    texts = (
        []
        if value is None
        else [
            TranscribedText(
                label="Passport No",
                value=value,
                piece=PIECE,
                second_reader_agrees=agrees,
            )
        ]
    )
    folder = tmp_path / "out"
    folder.mkdir(exist_ok=True)
    SavedReadings(
        file_stem="any name",
        document_id=file_sha256(tmp_path / "pdfs" / "pack_1.pdf"),
        template_id="deb_v1",
        page_count=2,
        owners=[PageOwner(page_index=i, person_index=0) for i in range(2)],
        pages=[
            SavedPage(index=i, page_type="application_form", texts=texts, requests=4)
            for i in range(2)
        ],
    ).save(folder / "any name_readings.json")
    return folder


def test_empty_sheet_has_headings_only_and_is_never_overwritten(tmp_path: Path) -> None:
    path = write_label_sheet(TEMPLATE, tmp_path / "labels.xlsx")
    lines = list(load_workbook(path)["Labels"].iter_rows(values_only=True))
    assert "passport" in lines[1]
    assert not any(cell for line in lines[2:] for cell in line)
    with pytest.raises(EvalError):
        write_label_sheet(TEMPLATE, path)


def test_blank_is_not_labelled_and_a_dash_is_an_empty_answer(tmp_path: Path) -> None:
    data = _import(tmp_path, {"passport": GOLD, "cin": "-"})
    path = data / "testsets" / "fake" / "pack_1" / "expected.json"
    assert json.loads(path.read_text(encoding="utf-8"))["rows"] == [
        {"passport": GOLD, "cin": None}
    ]


def test_a_pdf_outside_the_folder_is_refused(tmp_path: Path) -> None:
    path = _sheet(tmp_path, {"passport": GOLD, "pdf": "../pack_1.pdf"})
    with pytest.raises(EvalError):
        import_label_sheet(
            path, TEMPLATE, pdf_dir=tmp_path / "pdfs", set_id="x", data_dir=tmp_path
        )


@pytest.mark.parametrize(
    ("value", "agrees", "rule", "expected"),
    [
        # exact, wrong, not_found, silent_errors
        (GOLD, None, False, (1, 0, 0, 0)),
        ("K1234561", None, False, (0, 1, 0, 0)),
        (None, None, False, (0, 0, 1, 0)),
        (GOLD, True, True, (1, 0, 0, 0)),
        ("K1234561", True, True, (0, 1, 0, 1)),  # both readers wrong: must show
    ],
)
def test_scores(
    tmp_path: Path,
    value: str | None,
    agrees: bool | None,
    rule: bool,
    expected: tuple[int, int, int, int],
) -> None:
    data = _import(tmp_path, {"passport": GOLD})
    report = evaluate_readings(
        set_id="fake",
        readings_dir=_run(tmp_path, value, agrees=agrees),
        data_dir=data,
        by_rule=rule,
    )
    column = report.by_column["passport"]
    got = (column.exact, column.wrong, column.not_found, column.silent_errors)
    assert got == expected
    assert report.model_requests == 8 and report.total.answers == 1


def test_hidden_cases_are_left_out_unless_asked_for(tmp_path: Path) -> None:
    data = _import(tmp_path, {"passport": GOLD}, split="hidden")
    with pytest.raises(EvalError):
        evaluate_readings(
            set_id="fake", readings_dir=_run(tmp_path, GOLD), data_dir=data
        )


def test_command_writes_numbers_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _import(tmp_path, {"passport": GOLD})
    report = tmp_path / "report.json"
    arguments = ["readings", "--set", "fake", "--data-dir", str(data)]
    arguments += ["--readings-dir", str(_run(tmp_path, "K1234561"))]
    assert eval_main([*arguments, "--report", str(report)]) == 0
    shown = capsys.readouterr().out + report.read_text(encoding="utf-8")
    assert "passport" in shown
    assert GOLD not in shown and "K1234561" not in shown


def test_edit_distance() -> None:
    assert [edit_distance(*p) for p in (("", "ab"), ("abc", "abd"), ("ab", "ab"))] == [
        2,
        1,
        0,
    ]
