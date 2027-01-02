"""Columns filled by rule from the file and its pages, not read from a page.

Which columns these are, and every word they write, is template config
(``FieldSpec.derived`` and ``TemplateConfig.document_kinds``). A rule that
cannot tell leaves the column for a person, with the reason.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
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
from torus.mapping.answers import words
from torus.mapping.rows import (
    CARD_ADDRESS_GROUP,
    MAIN_ADDRESS_GROUP,
    FieldObservation,
    PlannedRow,
    further_homes,
)

REASON_COUNTED = "counted_from_file"
REASON_EVIDENCE_PAGE = "page_of"
REASON_FILE_NAME = "from_file_name"
REASON_FILE_NAME_ON_PAGE = "FILE NAME AND PAGE SAY THE SAME"
REASON_RULE = "filled_by_rule"
_TERMS_OF_A_TICKET = 3
REASON_UNKNOWN_DOCUMENT = "document_found_but_kind_unclear"
REASON_NO_SUCH_PAGE = "no_page_of_this_kind_found"
NOT_READ = "NOT READ:"  # how the note of every worked-out value starts
MAIN_CODE = "main"
_WHOLE_PAGE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


@dataclass(frozen=True)
class PageFacts:
    """What the rules may know about a page: its type and the words read on it."""

    index: int
    page_type: str | None = None
    text: str = ""
    columns_found: frozenset[str] = field(default_factory=frozenset)
    headings: frozenset[str] = field(default_factory=frozenset)


def document_kind(page: PageFacts, template: TemplateConfig) -> DocumentKind | None:
    """The one configured document this page shows, or None when unclear."""
    headed = [
        kind
        for kind in template.document_kinds
        if page.headings & {words(heading) for heading in kind.headings}
    ]
    if len(headed) == 1:
        return headed[0]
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


def page_kinds(
    pages: Sequence[PageFacts], template: TemplateConfig
) -> dict[int, DocumentKind | None]:
    """The document of each page; the back of a card belongs to its front.

    A card page that names no document and no person, right behind a card page that
    does, is that card's other side.
    """
    kinds = {page.index: document_kind(page, template) for page in pages}
    names = {f.key for f in template.fields if f.type is FieldType.NAME}
    by_index = {page.index: page for page in pages}
    for page in sorted(pages, key=lambda p: p.index):
        front = by_index.get(page.index - 1)
        if (
            kinds[page.index] is None
            and front is not None
            and page.page_type in template.address_row_page_types
            and front.page_type == page.page_type
            and page.columns_found
            and not page.columns_found & names
        ):
            kinds[page.index] = kinds[front.index]
    return kinds


def best_documents_first(
    observations: Sequence[FieldObservation],
    pages: Sequence[PageFacts],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """Where a column's own document answers it, other pages only fill a gap."""
    kinds = page_kinds(pages, template)
    by_id = {kind.id: kind for kind in template.document_kinds}
    best_types = {
        f.key: {t for name in f.best_documents for t in by_id[name].page_types}
        for f in template.fields
        if set(f.best_documents) <= set(by_id)
        and any(name.startswith("sanction") for name in f.best_documents)
    }

    def on_best(item: FieldObservation) -> bool:
        spec, kind = template.field(item.column_key), kinds.get(item.page_index)
        return spec is not None and kind is not None and kind.id in spec.best_documents

    def on_untitled(item: FieldObservation) -> bool:
        return kinds.get(item.page_index) is None and item.page_type in best_types.get(
            item.column_key, ()
        )

    def columns(on: Callable[[FieldObservation], bool]) -> set[str]:
        return {
            item.column_key
            for item in observations
            if on(item)
            and not item.doubtful_page
            and all(check.passed for check in item.validator_results)
        }

    answered = columns(on_best)
    # A bank paper whose title was not read counts when no titled one answers.
    untitled = columns(on_untitled) - answered
    return [
        item.model_copy(update={"off_route": True})
        if (item.column_key in answered and not on_best(item))
        or (item.column_key in untitled and not on_untitled(item))
        else item
        for item in observations
    ]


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
    kinds = page_kinds(pages, template)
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
                value = _evidence_page(spec, updated, kinds, plan)
            elif spec.derived == "file_name":
                value = _file_name(spec, file_stem, pages)
            elif spec.derived == "address_type":
                value = _address_type(spec, updated, template, plan, planned)
            elif spec.derived == "address_source":
                home = _address_home(updated, template, kinds)
                value = _source(spec, home, template, kinds)
            elif spec.derived == "source":
                source = updated.get(spec.derived_from or "")
                value = _source(spec, source, template, kinds)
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
        status=FieldStatus.CONFIRMED,
        confidence=1.0,
        evidence=[
            Evidence(region_id="file:last_page", page_index=count - 1, bbox=_WHOLE_PAGE)
        ],
        reason=REASON_COUNTED,
    )


def _evidence_page(
    spec: FieldSpec,
    row: Row,
    kinds: dict[int, DocumentKind | None],
    plan: PlannedRow | None,
) -> FieldValue | None:
    source = row.get(spec.derived_from or "")
    if source is None or not source.value:
        return None
    pages = {item.page_index for item in source.evidence}
    if not pages:
        return None
    # Of several pages with this figure the first is named, as is a page of its own.
    several, page = len(pages) > 1, min(pages)
    # The same figure on a sanction document: that is the page to name.
    same = _figure(source.value)
    coded = [
        item
        for item in (plan.values.get(source.column_key, []) if plan else [])
        if same is not None
        and not item.doubtful_page
        and _figure(item.text) == same
        and (other := kinds.get(item.page_index)) is not None
        and other.code
        and other.id in spec.best_documents
    ]
    here = kinds.get(page)
    if coded and (several or here is None or not here.code):
        page = coded[0].page_index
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


def _figure(text: str) -> float | None:
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    return float(numbers[0]) if len(numbers) == 1 else None


def _file_name(
    spec: FieldSpec, stem: str | None, pages: Sequence[PageFacts]
) -> FieldValue | None:
    """The number in the file name; certain when a page prints the same number."""
    if stem is None or not re.fullmatch(spec.file_name_pattern or "", stem):
        return None
    for page in pages:
        if re.search(rf"(?<!\d){re.escape(stem)}(?!\d)", page.text):
            return _rule_value(
                spec,
                stem,
                [_page_evidence(page.index)],
                reason=REASON_FILE_NAME_ON_PAGE,
                status=FieldStatus.CONFIRMED,
            )
    return _rule_value(spec, stem, [_page_evidence(0)], reason=REASON_FILE_NAME)


def _address(row: Row, template: TemplateConfig) -> FieldValue | None:
    """The first filled address line of a row: it speaks for the whole address.

    Without any line, its PIN code or city does.
    """
    for spec in template.scored_fields():
        value = row.get(spec.key)
        if spec.type is FieldType.ADDRESS and value is not None and value.value:
            return value
    parts = template.address_parts
    for key in (parts.pin, parts.city) if parts else ():
        value = row.get(key)
        if value is not None and value.value:
            return value
    return None


def _address_home(
    row: Row, template: TemplateConfig, kinds: dict[int, DocumentKind | None]
) -> FieldValue | None:
    """The part of the address that lies on the page most of its parts are from.

    A page of no known kind names no source, so a known document goes first.

    One line may be taken from another page that wrote it more clearly. A part that
    was worked out, not read, says nothing about where the address is from.
    """
    first = _address(row, template)
    parts = template.address_parts
    if first is None or parts is None or not first.evidence:
        return first
    cells = [
        cell
        for key in (*parts.lines, parts.city, parts.state, parts.pin)
        if (cell := row[key]).value
        and cell.evidence
        and not (cell.reason or "").startswith(NOT_READ)
    ]
    if not cells:
        return first
    known = [c for c in cells if kinds.get(c.evidence[0].page_index) is not None]
    if known and kinds.get(first.evidence[0].page_index) is None:
        cells, first = known, known[0]
    form = kinds.get(first.evidence[0].page_index)
    if form is not None and "application_form" in form.page_types:
        return first  # the customer's own form goes before papers that copy it
    count = Counter(cell.evidence[0].page_index for cell in cells)
    most = max(count.values())
    if count[first.evidence[0].page_index] == most:
        return first
    return next(c for c in cells if count[c.evidence[0].page_index] == most)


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
            if word in section and words[word] in template.address_type_codes:
                text = template.address_type_codes.get(words[word])
    if text is None:
        homes = [
            other
            for other in planned
            if other.person_index == plan.person_index
            and (
                other.address_group in (None, MAIN_ADDRESS_GROUP)
                or (other.address_group or "").startswith(CARD_ADDRESS_GROUP)
                or other.address_group in further_homes(template)
            )
        ]
        number = next((n for n, h in enumerate(homes, 1) if h is plan), 1)
        text = main if len(homes) < 2 else f"{main}{number}"
    return _rule_value(spec, text, address.evidence[:1])


def _source(
    spec: FieldSpec,
    value: FieldValue | None,
    template: TemplateConfig,
    kinds: dict[int, DocumentKind | None],
) -> FieldValue | None:
    if value is None or not value.value or not value.evidence:
        return None
    if value.evidence[0].page_index not in kinds:
        return None
    kind = kinds[value.evidence[0].page_index]
    text = kind.source_text if kind is not None else template.other_source_text
    return _rule_value(spec, text, value.evidence[:1])


def _document(
    spec: FieldSpec,
    pages: Sequence[PageFacts],
    kinds: dict[int, DocumentKind | None],
) -> FieldValue | None:
    found = [page for page in pages if page.page_type in spec.derived_page_types]
    if spec.derived == "document_present":
        wanted = {words(word) for word in spec.derived_words}
        found = [
            page
            for page in found
            if not wanted or wanted & set(words(page.text).split())
        ]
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
    wanted = {words(word) for word in spec.derived_words}
    terms = (
        sum(f" {term} " in f" {words(page.text)} " for term in wanted) for page in found
    )
    code = spec.derived_unclear_code if max(terms) >= _TERMS_OF_A_TICKET else None
    return _rule_value(spec, code, evidence, reason=REASON_UNKNOWN_DOCUMENT)


def _found_fields(
    spec: FieldSpec, row: Row, template: TemplateConfig
) -> FieldValue | None:
    labels: dict[str, Evidence] = {}
    lines = template.address_parts.lines if template.address_parts else []
    for key, label in template.found_labels.items():
        # An address without a house number has no first line, but it was found.
        same = lines if key in lines else [key]
        value = next(
            (v for k in same if (v := row.get(k)) and v.value and v.evidence), None
        )
        if value is not None:
            labels.setdefault(label, value.evidence[0])
    if not labels:
        return None
    return _rule_value(spec, ",".join(labels), list(labels.values()))
