"""Columns that are computed from the file, not read from a page.

Which columns these are is template config (``FieldSpec.derived``).
"""

from __future__ import annotations

from collections.abc import Sequence

from torus.config.schemas import Cardinality, FieldSpec, TemplateConfig
from torus.core.models import BBox, Evidence, FieldValue
from torus.core.protocols import Row
from torus.core.types import FieldStatus

REASON_COUNTED = "counted_from_file"
REASON_EVIDENCE_PAGE = "page_of"
_WHOLE_PAGE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def fill_derived(
    rows: Sequence[Row], template: TemplateConfig, *, page_count: int | None
) -> list[Row]:
    """Fill derived columns; ``page_count=None`` means the length is not known."""
    filled: list[Row] = []
    for index, row in enumerate(rows):
        updated = dict(row)
        for spec in template.scored_fields():
            if spec.derived is None:
                continue
            if spec.cardinality is Cardinality.PER_PACK and index > 0:
                continue
            value = (
                _page_count(spec, page_count)
                if spec.derived == "page_count"
                else _evidence_page(spec, row)
            )
            if value is not None:
                updated[spec.key] = value
        filled.append(updated)
    return filled


def _page_count(spec: FieldSpec, count: int | None) -> FieldValue | None:
    if not count:
        return None
    return FieldValue(
        column_key=spec.key,
        value=str(count),
        status=FieldStatus.LIKELY,
        confidence=1.0,
        evidence=[
            Evidence(region_id="file:last_page", page_index=count - 1, bbox=_WHOLE_PAGE)
        ],
        reason=REASON_COUNTED,
    )


def _evidence_page(spec: FieldSpec, row: Row) -> FieldValue | None:
    source = row.get(spec.derived_from or "")
    if source is None or not source.value:
        return None
    pages = {item.page_index for item in source.evidence}
    if len(pages) != 1:
        return None  # several pages: which one is a reviewer's decision
    return FieldValue(
        column_key=spec.key,
        value=str(pages.pop() + 1),
        status=source.status,
        confidence=source.confidence,
        evidence=source.evidence,
        reason=f"{REASON_EVIDENCE_PAGE}:{source.column_key}",
    )
