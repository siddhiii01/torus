"""Write local label and nearby-value diagnostic workbooks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LabelMatchRecord:
    """A detected PDF label and its DEB field match result."""

    pdf_label: str
    excel_field: str
    page_number: int
    status: str
    match_method: str
    score: float | None
    region_id: str


@dataclass(frozen=True)
class OcrBoxRecord:
    """Per-reader OCR text and consensus for one detected crop."""

    stage: str
    page_number: int
    region_id: str
    bbox: str
    pdf_label: str
    excel_field: str
    placement: str
    reader_outputs: tuple[tuple[str, str], ...]
    voted_text: str
    agreeing_readers: tuple[str, ...]
    dissenting_readers: tuple[str, ...]
    min_column_agreement: float | None
    normal_flow_selected: bool | None
    candidate_status: str


@dataclass(frozen=True)
class ValueCandidateRecord:
    """OCR readings from one candidate region around a matched label."""

    pdf_label: str
    excel_field: str
    page_number: int
    placement: str
    region_id: str
    bbox: str
    reader_readings: str
    voted_value: str
    reader_agreement: float | None
    normal_flow_selected: bool
    normal_status: str
    candidate_status: str


def write_label_matches(
    path: Path,
    matches: Sequence[LabelMatchRecord],
    value_candidates: Sequence[ValueCandidateRecord] = (),
    ocr_boxes: Sequence[OcrBoxRecord] = (),
) -> Path:
    """Write label matches and nearby OCR candidates to a local workbook."""
    from openpyxl import Workbook  # type: ignore[import-untyped]
    from openpyxl.styles import Font  # type: ignore[import-untyped]

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Label matches"
    headers = (
        "PDF label",
        "DEB Excel field",
        "Page number",
        "Status",
        "Match method",
        "Similarity score",
        "Region ID",
    )
    for column, header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column, value=header)
        cell.font = Font(bold=True)

    for row_number, match in enumerate(matches, start=2):
        ocr_values: tuple[str | int | float | None, ...] = (
            match.pdf_label,
            match.excel_field,
            match.page_number,
            match.status,
            match.match_method,
            match.score,
            match.region_id,
        )
        for column, value in enumerate(ocr_values, start=1):
            cell = sheet.cell(row=row_number, column=column, value=value)
            if isinstance(value, str):
                cell.data_type = "s"
        if match.score is not None:
            sheet.cell(row=row_number, column=6).number_format = "0.000"
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    values_sheet = workbook.create_sheet("Nearby values")
    value_headers = (
        "PDF label",
        "DEB Excel field",
        "Page number",
        "Placement",
        "Candidate region",
        "Candidate bbox (normalized)",
        "Reader readings",
        "Voted value",
        "Reader agreement",
        "Selected by normal flow",
        "Normal flow status",
        "Candidate status",
    )
    for column, header in enumerate(value_headers, start=1):
        cell = values_sheet.cell(row=1, column=column, value=header)
        cell.font = Font(bold=True)

    for row_number, candidate in enumerate(value_candidates, start=2):
        values = (
            candidate.pdf_label,
            candidate.excel_field,
            candidate.page_number,
            candidate.placement,
            candidate.region_id,
            candidate.bbox,
            candidate.reader_readings,
            candidate.voted_value,
            candidate.reader_agreement,
            candidate.normal_flow_selected,
            candidate.normal_status,
            candidate.candidate_status,
        )
        for column, value in enumerate(values, start=1):
            cell = values_sheet.cell(row=row_number, column=column, value=value)
            if isinstance(value, str):
                cell.data_type = "s"
        if candidate.reader_agreement is not None:
            values_sheet.cell(row=row_number, column=9).number_format = "0.000"
    values_sheet.freeze_panes = "A2"
    values_sheet.auto_filter.ref = values_sheet.dimensions

    ocr_sheet = workbook.create_sheet("OCR by box")
    reader_names = sorted(
        {reader for item in ocr_boxes for reader, _ in item.reader_outputs}
    )
    ocr_headers = (
        "Page number",
        "Stage",
        "DEB Excel field",
        "PDF label",
        "Placement",
        "Region ID",
        "Box coordinates",
        *reader_names,
        "Voted text",
        "Selected by normal flow",
        "Candidate status",
        "Agreeing readers",
        "Dissenting readers",
        "Minimum character agreement",
    )
    for column, header in enumerate(ocr_headers, start=1):
        cell = ocr_sheet.cell(row=1, column=column, value=header)
        cell.font = Font(bold=True)

    field_by_region = {
        (match.page_number, match.region_id): match.excel_field
        for match in matches
        if match.excel_field
    }
    for row_number, item in enumerate(ocr_boxes, start=2):
        excel_field = item.excel_field or field_by_region.get(
            (item.page_number, item.region_id), ""
        )
        reader_text = dict(item.reader_outputs)
        box_values: tuple[str | int | float | None, ...] = (
            item.page_number,
            item.stage,
            excel_field,
            item.pdf_label,
            item.placement,
            item.region_id,
            item.bbox,
            *(reader_text.get(name, "") for name in reader_names),
            item.voted_text,
            item.normal_flow_selected,
            item.candidate_status,
            ", ".join(item.agreeing_readers),
            ", ".join(item.dissenting_readers),
            item.min_column_agreement,
        )
        for column, value in enumerate(box_values, start=1):
            cell = ocr_sheet.cell(row=row_number, column=column, value=value)
            if isinstance(value, str):
                cell.data_type = "s"
        if item.min_column_agreement is not None:
            ocr_sheet.cell(
                row=row_number, column=len(ocr_headers)
            ).number_format = "0.000"
    ocr_sheet.freeze_panes = "A2"
    ocr_sheet.auto_filter.ref = ocr_sheet.dimensions

    workbook.save(path)
    return path
