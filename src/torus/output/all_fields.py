"""Workbook of everything read in one file: every label and value, no template."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openpyxl import Workbook  # type: ignore[import-untyped]
from openpyxl.cell.cell import (  # type: ignore[import-untyped]
    ILLEGAL_CHARACTERS_RE,
)
from openpyxl.styles import Alignment, Font  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from torus.service.readings import SavedReadings

VALUES_SHEET = "All fields"
EMPTY_SHEET = "Labels without answer"
VALUE_HEADERS = ("Page", "Page type", "Section", "Label", "Value", "Confidence")
EMPTY_HEADERS = ("Page", "Page type", "Section", "Label")
_WIDTHS = (8, 22, 34, 44, 56, 12)


def write_all_fields(saved: SavedReadings, path: Path) -> int:
    """Write what was read, in page order, and return how many values there are.

    Nothing is checked, corrected or left out: this is what the model answered.
    """
    book = Workbook()
    values = book.active
    assert values is not None
    values.title = VALUES_SHEET
    empty = book.create_sheet(EMPTY_SHEET)
    values.append(VALUE_HEADERS)
    empty.append(EMPTY_HEADERS)
    count = 0
    for page in sorted(saved.pages, key=lambda item: item.index):
        start = (page.index + 1, page.page_type or "")
        for text in page.texts:
            _add(
                values,
                (*start, text.section, text.label, text.value, text.model_confidence),
            )
            count += 1
        for text in page.empty:
            _add(empty, (*start, text.section, text.label))
    for sheet in (values, empty):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell, width in zip(sheet[1], _WIDTHS, strict=False):
            cell.font = Font(bold=True)
            sheet.column_dimensions[cell.column_letter].width = width
    part = path.with_name(f"{path.name}.part")
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(part)
    os.replace(part, path)
    return count


def _add(sheet: Any, items: tuple[object, ...]) -> None:
    row = sheet.max_row + 1
    for column, item in enumerate(items, start=1):
        cell = sheet.cell(row, column)
        if isinstance(item, str):
            cell.value = ILLEGAL_CHARACTERS_RE.sub("", item)
            # openpyxl turns a leading "=" into a formula; force plain text.
            cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        elif item is not None:
            cell.value = item
            if isinstance(item, float):
                cell.number_format = "0%"
