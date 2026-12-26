"""Columns filled by rule from the file and its pages, not read from a page.

Which columns these are, and every word they write, is template config
(``FieldSpec.derived`` and ``TemplateConfig.document_kinds``). A rule that
cannot tell leaves the column for a person, with the reason.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from torus.config.schemas import (
    Cardinality,
    DocumentKind,
    FieldSpec,
    TemplateConfig,
)
from torus.core.models import BBox, Evidence, FieldValue
from torus.core.protocols import Row
from torus.core.types import FieldStatus, FieldType
from torus.mapping.rows import CARD_ADDRESS_GROUP, MAIN_ADDRESS_GROUP, PlannedRow

REASON_COUNTED = "counted_from_file"
REASON_EVIDENCE_PAGE = "page_of"
REASON_FILE_NAME = "from_file_name"
REASON_RULE = "filled_by_rule"
REASON_UNKNOWN_DOCUMENT = "document_found_but_kind_unclear"
REASON_NO_SUCH_PAGE = "no_page_of_this_kind_found"
MAIN_CODE = "main"
_WHOLE_PAGE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


@dataclass(frozen=True)
class PageFacts:
    """What the rules may know about a page: its type and the words read on it."""

    index: int
    page_type: str | None = None
    text: str = ""
    columns_found: frozenset[str] = field(default_factory=frozenset)


def document_kind(page: PageFacts, template: TemplateConfig) -> DocumentKind | None:
    """The one configured document this page shows, or None when unclear."""
    kinds = [k for k in template.document_kinds if page.page_type in k.page_types]
    text = " " + " ".join(re.findall(r"[^\W_]+", page.text.casefold())) + " "
    scores = {
        kind.id: sum(f" {word.casefold()} " in text for word in kind.words)
        + 2 * (kind.number_field in page.columns_found)
        for kind in kinds
    }
    best = max(scores.values(), default=0)
    if best:
        winners = [k for k in kinds if scores[k.id] == best]
        return winners[0] if len(winners) == 1 else None
    default = [k for k in kinds if not k.words]
    return default[0] if len(default) == 1 else None


def fill_derived(
    rows: Sequence[Row],
    template: TemplateConfig,
    *,
    page_count: int | None,
    planned: Sequence[PlannedRow] = (),
    pages: Sequence[PageFacts] = (),
    file_stem: str | None = None,
) -> list[Row]:
    """Fill derived columns; ``page_count=None`` means the length is not known."""
    facts = {page.index: page for page in pages}
    kinds = {page.index: document_kind(page, template) for page in pages}
    filled: list[Row] = []
    for index, row in enumerate(rows):
        updated = dict(row)
        plan = planned[index] if index < len(planned) else None
        # Columns that list other columns come last.
        for spec in sorted(
            template.scored_fields(), key=lambda s: s.derived == "found_fields"
        ):
            if spec.derived is None:
                continue
            every_row = spec.derived == "file_name"
            if spec.cardinality is Cardinality.PER_PACK and index and not every_row:
                continue
            value: FieldValue | None = None
            if spec.derived == "page_count":
                value = _page_count(spec, page_count)
            elif spec.derived == "evidence_page":
                value = _evidence_page(spec, updated, kinds)
            elif spec.derived == "file_name":
                value = _file_name(spec, file_stem)
            elif spec.derived == "address_type":
                value = _address_type(spec, updated, template, plan, planned)
            elif spec.derived == "address_source":
                value = _source(spec, _address(updated, template), template, facts)
            elif spec.derived == "source":
                source = updated.get(spec.derived_from or "")
                value = _source(spec, source, template, facts)
            elif spec.derived == "found_fields":
                value = _found_fields(spec, updated, template)
            elif pages:
                value = _document(spec, pages, kinds)
            if value is not None:
                updated[spec.key] = value
        filled.append(updated)
    return filled


def _rule_value(
    spec: FieldSpec,
    text: str | None,
    evidence: Sequence[Evidence],
    *,
    reason: str = REASON_RULE,
    status: FieldStatus = FieldStatus.NEEDS_REVIEW,
) -> FieldValue:
    return FieldValue(
        column_key=spec.key,
        value=text,
        status=status,
        confidence=0.0,
        evidence=list(evidence),
        reason=reason,
    )


def _page_evidence(index: int) -> Evidence:
    return Evidence(region_id=f"page:{index}", page_index=index, bbox=_WHOLE_PAGE)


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


def _evidence_page(
    spec: FieldSpec, row: Row, kinds: dict[int, DocumentKind | None]
) -> FieldValue | None:
    source = row.get(spec.derived_from or "")
    if source is None or not source.value:
        return None
    pages = {item.page_index for item in source.evidence}
    if len(pages) != 1:
        return None  # several pages: which one is a reviewer's decision
    page = pages.pop()
    kind = kinds.get(page)
    code = f"({kind.code})" if kind is not None and kind.code else ""
    return FieldValue(
        column_key=spec.key,
        value=f"{page + 1}{code}",
        status=source.status,
        confidence=source.confidence,
        evidence=source.evidence,
        reason=f"{REASON_EVIDENCE_PAGE}:{source.column_key}",
    )


def _file_name(spec: FieldSpec, stem: str | None) -> FieldValue | None:
    if stem is None or not re.fullmatch(spec.file_name_pattern or "", stem):
        return None
    return _rule_value(spec, stem, [_page_evidence(0)], reason=REASON_FILE_NAME)


def _address(row: Row, template: TemplateConfig) -> FieldValue | None:
    """The first filled address line of a row: it speaks for the whole address."""
    for spec in template.scored_fields():
        value = row.get(spec.key)
        if spec.type is FieldType.ADDRESS and value is not None and value.value:
            return value
    return None


def _address_type(
    spec: FieldSpec,
    row: Row,
    template: TemplateConfig,
    plan: PlannedRow | None,
    planned: Sequence[PlannedRow],
) -> FieldValue | None:
    address = _address(row, template)
    main = template.address_type_codes.get(MAIN_CODE)
    if address is None or plan is None or main is None:
        return None
    words = {w.casefold(): w for w in template.address_row_sections}
    text: str | None = None
    if plan.address_group is not None and plan.address_group in words:
        text = template.address_type_codes.get(words[plan.address_group])
    elif plan.address_group in (None, MAIN_ADDRESS_GROUP):
        # The only address found may itself be the office one.
        section = {
            word
            for item in address.evidence
            for word in (item.section_id or "").casefold().split("_")
        }
        for word in words:
            if word in section:
                text = template.address_type_codes.get(words[word])
    if text is None:
        homes = [
            other
            for other in planned
            if other.person_index == plan.person_index
            and (
                other.address_group in (None, MAIN_ADDRESS_GROUP)
                or (other.address_group or "").startswith(CARD_ADDRESS_GROUP)
            )
        ]
        number = next((n for n, h in enumerate(homes, 1) if h is plan), 1)
        text = main if len(homes) < 2 else f"{main}{number}"
    return _rule_value(spec, text, address.evidence[:1])


def _source(
    spec: FieldSpec,
    value: FieldValue | None,
    template: TemplateConfig,
    pages: dict[int, PageFacts],
) -> FieldValue | None:
    if value is None or not value.value or not value.evidence:
        return None
    page = pages.get(value.evidence[0].page_index)
    if page is None:
        return None
    kind = document_kind(page, template)
    text = kind.source_text if kind is not None else template.other_source_text
    return _rule_value(spec, text, value.evidence[:1])


def _document(
    spec: FieldSpec,
    pages: Sequence[PageFacts],
    kinds: dict[int, DocumentKind | None],
) -> FieldValue | None:
    found = [page for page in pages if page.page_type in spec.derived_page_types]
    if spec.derived == "document_present":
        if found:
            return _rule_value(spec, "Yes", [_page_evidence(found[0].index)])
        # The evidence is the whole file: every page was typed, none was this kind.
        whole = Evidence(
            region_id="file:all_pages", page_index=pages[-1].index, bbox=_WHOLE_PAGE
        )
        return _rule_value(spec, "No", [whole], reason=REASON_NO_SUCH_PAGE)
    if not found:
        return None
    for page in found:
        kind = kinds.get(page.index)
        if kind is not None and kind.code:
            return _rule_value(spec, kind.code, [_page_evidence(page.index)])
    evidence = [_page_evidence(found[0].index)]
    return _rule_value(spec, None, evidence, reason=REASON_UNKNOWN_DOCUMENT)


def _found_fields(
    spec: FieldSpec, row: Row, template: TemplateConfig
) -> FieldValue | None:
    labels: dict[str, Evidence] = {}
    for key, label in template.found_labels.items():
        value = row.get(key)
        if value is not None and value.value and value.evidence:
            labels.setdefault(label, value.evidence[0])
    if not labels:
        return None
    return _rule_value(spec, ",".join(labels), list(labels.values()))
