"""Live progress workbook (synthetic values only)."""

from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import BBox, FieldLocalization
from torus.core.types import FieldType
from torus.output.live import STAGE_FINAL, STAGE_PAGE_READ, LiveSheet


def _template() -> TemplateConfig:
    return TemplateConfig(
        id="t",
        fields=[
            FieldSpec(
                key="mobile_no",
                excel_header="Mobile No",
                excel_col=2,
                description="Synthetic.",
                type=FieldType.TEXT,
            )
        ],
    )


def _found(value: str) -> FieldLocalization:
    return FieldLocalization(
        field_key="mobile_no",
        field_label="Mobile",
        section_id="contact",
        page_index=0,
        label_bbox=BBox(x0=0.1, y0=0.1, x1=0.2, y1=0.15),
        value_bbox=BBox(x0=0.3, y0=0.1, x1=0.6, y1=0.15),
        value=value,
        method="gemma_page_vlm",
    )


def _rows(path: Path) -> list[tuple[object, ...]]:
    return list(load_workbook(path).active.iter_rows(min_row=2, values_only=True))


def test_page_batch_then_final_value_update_the_same_row(tmp_path: Path) -> None:
    live = LiveSheet(tmp_path / "out.live.xlsx", _template())

    live.page_values(0, [_found("1111")])
    rows = _rows(live.path)
    assert len(rows) == 1
    assert rows[0][0] == "Mobile No" and rows[0][5] == "1111"
    assert rows[0][6] == STAGE_PAGE_READ

    live.final_value(
        "mobile_no",
        0,
        pdf_label="Mobile",
        section="contact",
        value="1112",
        status="needs_review",
    )
    rows = _rows(live.path)
    assert len(rows) == 1
    assert rows[0][5] == "1112" and rows[0][6] == STAGE_FINAL

    # A late page batch never overwrites a final value.
    live.page_values(0, [_found("9999")])
    assert _rows(live.path)[0][5] == "1112"


def test_formula_like_values_are_stored_as_text(tmp_path: Path) -> None:
    live = LiveSheet(tmp_path / "out.live.xlsx", _template())
    live.page_values(0, [_found("=1+1")])
    cell = load_workbook(live.path).active.cell(row=2, column=6)
    assert cell.value == "=1+1" and cell.data_type == "s"
