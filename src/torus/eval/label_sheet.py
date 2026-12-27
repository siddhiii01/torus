"""Label many documents in one Excel sheet instead of typing at a prompt.

The empty sheet has headings only. A person fills one line per output row and the
import turns it into the usual test-set folders under ``TORUS_DATA_DIR``. The
filled sheet holds customer data: keep it outside the repository.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook  # type: ignore[import-untyped]
from openpyxl.styles import Font  # type: ignore[import-untyped]

from torus.config.schemas import TemplateConfig
from torus.core.errors import EvalError
from torus.eval.label import (
    LabelCaseRequest,
    LabelledCaseResult,
    label_fields,
    write_labelled_case,
)
from torus.eval.schema import ExpectedCell, Split

PDF_COLUMN = "PDF FILE"
SPLIT_COLUMN = "SPLIT (dev or hidden)"
_EMPTY_MARK = "-"
_HELP = (
    "One line per row of the final Excel; repeat the PDF file name for each.",
    "Type exactly what the document says.",
    "Leave a cell blank when you did not check it: it is not scored.",
    "Type - when you checked and the document has no answer.",
    "Mark about a quarter of the PDFs hidden: they are only for the final test.",
    "This file holds customer data once filled. Do not commit or share it.",
)


def write_label_sheet(template: TemplateConfig, path: Path) -> Path:
    if path.exists():
        raise EvalError(f"{path.name} already exists; it may hold labels")
    book = Workbook()
    sheet = book.active
    sheet.title = "Labels"
    fields = label_fields(template)
    # The second line carries the column keys, which the import relies on.
    sheet.append([PDF_COLUMN, SPLIT_COLUMN, *(f.excel_header for f in fields)])
    sheet.append(["pdf", "split", *(f.key for f in fields)])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "C3"
    # Text cells keep leading zeros and long numbers as typed.
    for column in range(1, len(fields) + 3):
        for line in range(3, 203):
            sheet.cell(row=line, column=column).number_format = "@"
    notes = book.create_sheet("How to fill")
    for text in _HELP:
        notes.append([text])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def import_label_sheet(
    path: Path,
    template: TemplateConfig,
    *,
    pdf_dir: Path,
    set_id: str,
    data_dir: Path | None = None,
    force: bool = False,
) -> list[LabelledCaseResult]:
    """Write one case per PDF named in the sheet. Nothing is written on an error."""
    if not path.is_file():
        raise EvalError(f"label sheet not found: {path.name}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if "Labels" not in book.sheetnames:
            raise EvalError("the workbook has no 'Labels' sheet")
        lines = list(book["Labels"].iter_rows(values_only=True))
    finally:
        book.close()
    if len(lines) < 2 or lines[1][:2] != ("pdf", "split"):
        raise EvalError("line 2 of the sheet must keep the column keys")
    keys = [str(key) if key is not None else "" for key in lines[1]]
    rows: dict[str, list[dict[str, ExpectedCell]]] = {}
    splits: dict[str, Split] = {}
    for number, line in enumerate(lines[2:], start=3):
        if all(cell is None or not str(cell).strip() for cell in line):
            continue
        name = str(line[0] or "").strip()
        if not name:
            raise EvalError(f"line {number}: the PDF file name is missing")
        try:
            split = Split(str(line[1] or Split.DEV.value).strip().lower())
        except ValueError:
            raise EvalError(f"line {number}: split must be dev or hidden") from None
        if splits.setdefault(name, split) is not split:
            raise EvalError(f"line {number}: one PDF has two different splits")
        row = {
            key: _cell(value, number, key)
            for key, value in zip(keys[2:], line[2:], strict=False)
            if key and value is not None and str(value).strip()
        }
        rows.setdefault(name, []).append(row)
    if not rows:
        raise EvalError("the sheet has no filled lines")
    requests = [
        LabelCaseRequest(
            pdf_path=_pdf(pdf_dir, name),
            set_id=set_id,
            case_id=Path(name).stem,
            template=template,
            split=splits[name],
            rows=case_rows,
            force=force,
        )
        for name, case_rows in rows.items()
    ]
    return [write_labelled_case(request, data_dir=data_dir) for request in requests]


def _pdf(folder: Path, name: str) -> Path:
    path = folder / name
    # A name, not a path: the sheet must not reach outside the given folder.
    if Path(name).name != name or not path.is_file():
        raise EvalError("a PDF named in the sheet is not in the given folder")
    return path


def _cell(value: object, line: int, key: str) -> ExpectedCell:
    if isinstance(value, datetime | date):
        return value.strftime("%d/%m/%Y")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, bool | int | float | str):
        text = str(value).strip()
        return None if text == _EMPTY_MARK else text
    raise EvalError(f"line {line}, column {key}: unsupported cell")
