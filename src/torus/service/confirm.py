"""Confirm a cell that was read the same twice, so nobody has to check it.

Switched by ``confidence.confirm_by_rule``. The vision model reads every value;
local OCR is only the backup that has to read the same characters. All of these
must hold:

* the value in the cell was read by both, character for character;
* the column has a check that can tell a wrong kind of value, and it passes all;
* it came from a page this column expects, or corrects the spelling of one;
* the model was not unsure of any part of it (when it gives a confidence);
* no different answer competes for the cell.

Two different pages that say the same are as good as two readers: the value was
written twice. Then the second reader is not needed, but all the other points are.

This is a rule, not a calibrated probability: its error rate is known only from
labelled documents (``python -m torus.eval readings --confirm-by-rule``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torus.config.schemas import TemplateConfig
from torus.core.models import WORKED_OUT_LABEL, FieldValue
from torus.core.types import FieldStatus, FieldType
from torus.mapping.answers import same_but_misread
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.validate.lookup import state_of_pin

RULE_CONFIRMED = "BOTH READERS AGREE AND CHECKS PASSED"
PAGES_CONFIRMED = "TWO PAGES AGREE AND CHECKS PASSED"
CONFLICT = "CONFLICT"
# Passed by almost any words, so it cannot show that the right text was picked.
_WEAK_CHECKS = frozenset({"short_text"})


def confirm_cells(
    rows: Sequence[Mapping[str, FieldValue]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    *,
    min_confidence: float,
) -> list[dict[str, FieldValue]]:
    by_region = {item.region_id: item for item in observations}
    by_column: dict[str, list[FieldObservation]] = {}
    for item in observations:
        by_column.setdefault(item.column_key, []).append(item)
    return [
        {
            key: _confirmed(cell, RULE_CONFIRMED)
            if _holds(cell, by_region, by_column, template, min_confidence)
            else _confirmed(cell, PAGES_CONFIRMED)
            if _on_two_pages(cell, by_column, template, min_confidence)
            else cell
            for key, cell in row.items()
        }
        for row in rows
    ]


def _on_two_pages(
    cell: FieldValue,
    by_column: Mapping[str, Sequence[FieldObservation]],
    template: TemplateConfig,
    min_confidence: float,
) -> bool:
    spec = template.field(cell.column_key)
    value = compact_text(str(cell.value or ""))
    if (
        spec is None
        or spec.derived is not None
        or cell.status is not FieldStatus.NEEDS_REVIEW
        or not value
        or CONFLICT in (cell.reason or "")
    ):
        return False
    same = [
        item
        for item in by_column.get(cell.column_key, ())
        if compact_text(item.text) == value
        and not item.doubtful_page
        and not item.off_route
        and item.pdf_label != WORKED_OUT_LABEL
        and any(c.validator_name not in _WEAK_CHECKS for c in item.validator_results)
        and (
            all(check.proven for check in item.validator_results)
            # Without the post office list a PIN is only partly checked.
            or (
                spec.type is FieldType.PIN
                and all(check.passed for check in item.validator_results)
                and state_of_pin(value) is not None
            )
        )
    ]
    return len({item.page_index for item in same}) >= 2 and any(
        (item.model_confidence or 0.0) >= min_confidence for item in same
    )


def _confirmed(cell: FieldValue, rule: str) -> FieldValue:
    reason = "; ".join(filter(None, [rule, cell.reason]))
    return cell.model_copy(update={"status": FieldStatus.CONFIRMED, "reason": reason})


def _holds(
    cell: FieldValue,
    by_region: Mapping[str, FieldObservation],
    by_column: Mapping[str, Sequence[FieldObservation]],
    template: TemplateConfig,
    min_confidence: float,
) -> bool:
    spec = template.field(cell.column_key)
    value = compact_text(str(cell.value or ""))
    if (
        spec is None
        or spec.derived is not None
        or cell.status is not FieldStatus.NEEDS_REVIEW
        or not value
        or CONFLICT in (cell.reason or "")
    ):
        return False
    witnesses = [
        by_region[e.region_id] for e in cell.evidence if e.region_id in by_region
    ]
    if not witnesses or any(
        item.column_key != cell.column_key
        or item.doubtful_page
        # Two readings by the same model differ, or the closer one was unreadable.
        or item.second_look not in (None, "same")
        or compact_text(item.text) != value
        or all(c.validator_name in _WEAK_CHECKS for c in item.validator_results)
        or not all(check.proven for check in item.validator_results)
        for item in witnesses
    ):
        return False
    known = [i.model_confidence for i in witnesses if i.model_confidence is not None]
    return (
        any(item.second_reader_agrees for item in witnesses)
        and (not known or max(known) >= min_confidence)
        and any(
            not item.off_route
            and not item.doubtful_page
            and same_but_misread(compact_text(item.text), value)
            for item in by_column.get(cell.column_key, ())
        )
    )
