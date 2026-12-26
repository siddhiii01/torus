"""Live progress workbook: rewritten as values arrive during a run.

A slow local model can take many minutes per page. This file lets a person
watch values appear (first the model's page-level reading of each batch, then
the final value of each field) instead of waiting for the end of the run. It is
a progress view only; the client workbook is still written once, at the end.

The file holds document values, exactly like the final output workbook, so it
is written only next to the output the user asked for. Nothing here is logged.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from torus.config.schemas import TemplateConfig
from torus.core.models import FieldLocalization
from torus.logging import get_logger

log = get_logger(__name__)

STAGE_PAGE_READ = "page_read (model, whole page)"
STAGE_FINAL = "final (after crop read)"

_HEADERS = (
    "Excel column",
    "Column key",
    "Page",
    "PDF label",
    "Section",
    "Value",
    "Stage",
    "Status",
    "Note",
    "Updated",
)


@dataclass
class _Entry:
    excel_header: str
    excel_col: int
    column_key: str
    page: int
    pdf_label: str
    section: str
    value: str
    stage: str
    status: str
    note: str
    updated: str


class LiveSheet:
    """Keeps one row per (column, page, section, label) and saves after each update."""

    def __init__(self, path: Path, template: TemplateConfig) -> None:
        self.path = path
        self._fields = {field.key: field for field in template.fields}
        self._entries: dict[tuple[str, int, str, str], _Entry] = {}
        # Page batches can report from a worker thread while the main thread
        # records final values.
        self._lock = threading.Lock()
        self._warned = False

    def page_values(
        self, page_index: int, localizations: Sequence[FieldLocalization]
    ) -> None:
        """Record the model's whole-page reading for one batch of fields."""
        with self._lock:
            for item in localizations:
                key = (item.field_key, page_index, item.section_id, item.field_label)
                existing = self._entries.get(key)
                if existing is not None and existing.stage == STAGE_FINAL:
                    continue
                self._entries[key] = self._entry(
                    item.field_key,
                    page_index,
                    pdf_label=item.field_label,
                    section=item.section_id,
                    value=item.value,
                    stage=STAGE_PAGE_READ,
                    status="pending",
                    note="" if item.value else "label found, no value read yet",
                )
            self._save()

    def final_value(
        self,
        column_key: str,
        page_index: int,
        *,
        pdf_label: str,
        section: str,
        value: str,
        status: str,
        note: str = "",
    ) -> None:
        """Record the value a field ended with on this page."""
        with self._lock:
            key = (column_key, page_index, section, pdf_label)
            self._entries[key] = self._entry(
                column_key,
                page_index,
                pdf_label=pdf_label,
                section=section,
                value=value,
                stage=STAGE_FINAL,
                status=status,
                note=note,
            )
            self._save()

    def _entry(
        self,
        column_key: str,
        page_index: int,
        *,
        pdf_label: str,
        section: str,
        value: str,
        stage: str,
        status: str,
        note: str,
    ) -> _Entry:
        spec = self._fields.get(column_key)
        return _Entry(
            excel_header=spec.excel_header if spec is not None else column_key,
            excel_col=(spec.excel_col or 0) if spec is not None else 0,
            column_key=column_key,
            page=page_index + 1,
            pdf_label=pdf_label,
            section=section,
            value=value,
            stage=stage,
            status=status,
            note=note,
            updated=time.strftime("%H:%M:%S"),
        )

    def _save(self) -> None:
        from openpyxl import Workbook  # type: ignore[import-untyped]
        from openpyxl.styles import Font  # type: ignore[import-untyped]

        wb = Workbook()
        ws = wb.active
        ws.title = "live"
        for column, header in enumerate(_HEADERS, start=1):
            ws.cell(row=1, column=column, value=header).font = Font(bold=True)
        rows = sorted(
            self._entries.values(),
            key=lambda e: (e.page, e.excel_col, e.column_key, e.section),
        )
        for row_number, entry in enumerate(rows, start=2):
            values = (
                entry.excel_header,
                entry.column_key,
                entry.page,
                entry.pdf_label,
                entry.section,
                entry.value,
                entry.stage,
                entry.status,
                entry.note,
                entry.updated,
            )
            for column, item in enumerate(values, start=1):
                cell = ws.cell(row=row_number, column=column, value=item)
                if isinstance(item, str):
                    cell.data_type = "s"  # never let a value become a formula
        ws.freeze_panes = "A2"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.stem}.tmp{self.path.suffix}")
        try:
            wb.save(tmp)
            os.replace(tmp, self.path)
        except OSError as exc:
            # Usually the file is open in Excel (Windows locks it). The run must
            # go on; the next update tries again.
            if not self._warned:
                log.warning("live_sheet_not_saved", error_type=type(exc).__name__)
                self._warned = True
