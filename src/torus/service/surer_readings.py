"""A chosen value that was read unsurely gives way to a surer reading of the same thing.

Only values that were read are used, nothing is worked out, and each changed cell asks
for a check. The name: another spelling of the same person, which the other papers
support best. The town: one unsure word against a town that several pages show clearly.
The mobile: the customer's own telephone line, also with a name in brackets behind it.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import TemplateConfig
from torus.core.models import Evidence, FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.english import OTHER_SCRIPT
from torus.readers.general_vlm.transcription import compact_text

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

NOTE_NAME = "THE SPELLING THAT WAS READ MORE SURELY"
NOTE_TOWN = "THE TOWN THAT SEVERAL PAGES SHOW CLEARLY"
NOTE_PHONE = "ON THE CUSTOMER'S TELEPHONE LINE, WITH ANOTHER NAME BEHIND IT"
_UNSURE, _SURE, _CLEAR = 0.5, 0.65, 0.9
_SAME_NAME = 0.74
_TOWN_PAGES = 3
_LONG = 4
_RELATION = re.compile(
    r"\W+(?:[swdh]\s?/\s?[o0]\b|(?:son|wife|daughter) of\b).*$", re.I | re.S
)
_TITLE = r"(?:mrs?|ms|miss|messe?rs|m/s|shri|sri|smt|kum|dr)\b\.?"
# "Mr/Mrs/Ms" is printed on the form; a lone "Mr" is a title. Neither is the name.
_PRINTED_TITLE = re.compile(
    rf"^\W*(?:{_TITLE}(?:\s*/\s*{_TITLE})+|mrs?\b\.?)[\s.:/]*", re.IGNORECASE
)
_IN_BRACKETS = re.compile(r"\s*\([^)]*\)?\s*$")
_OTHER_PERSON = re.compile(
    r"guarant|father|husband|spouse|witness|nominee|referen|co-?\s?(?:applicant|borrower)",
    re.IGNORECASE,
)
_PHONE = re.compile(r"phone|mobile|\bcell|\bph\b", re.IGNORECASE)
_NAMED_NUMBER = re.compile(r"\W*([6-9]\d{9})\s*\(\s*[A-Za-z][A-Za-z. ]+\)\W*")


def surer_readings(
    rows: Sequence[Row], pages: Pages, template: TemplateConfig
) -> list[Row]:
    """The same rows, with a surer reading in the three cells that allow one."""
    if not rows:
        return []
    first = _named(dict(rows[0]), pages, template)
    first = _town(first, pages, template)
    first = _phone(first, pages)
    result: list[Row] = [first]
    for row in rows[1:]:
        same = {
            key: first[key]
            for key in template.same_person_names
            if key in row and row[key].value == rows[0][key].value
        }
        result.append({**row, **same})
    return result


def _confidence(cell: FieldValue, pages: Pages) -> float | None:
    """How surely the model read this cell, on the page it was taken from."""
    shown = {e.page_index for e in cell.evidence}
    own = compact_text(cell.value or "")
    found = [
        text.model_confidence
        for index, texts in pages
        if index in shown
        for text in texts
        if text.model_confidence is not None and own and own in compact_text(text.value)
    ]
    return max(found, default=None)


def _letters(name: str) -> str:
    return "".join(w for w in re.findall(r"[a-z]+", name.casefold()) if len(w) > 2)


def _like(left: str, right: str) -> float:
    return SequenceMatcher(None, _letters(left), _letters(right)).ratio()


def _named(row: Row, pages: Pages, template: TemplateConfig) -> Row:
    keys = [k for k in template.same_person_names if k in row and row[k].value]
    readings: list[tuple[str, float, int, TranscribedText]] = []
    for index, texts in pages:
        for text in texts:
            name = _PRINTED_TITLE.sub("", _IN_BRACKETS.sub("", text.value))
            name = _RELATION.sub("", name).strip(" .,:")
            if (
                text.asked_field in template.same_person_names
                and len(_letters(name)) >= _LONG
                and not OTHER_SCRIPT.search(name)
                and not re.search(r"\d", name)
                and not _OTHER_PERSON.search(f"{text.section} {text.label}")
            ):
                readings.append((name, text.model_confidence or 0.0, index, text))
    updated = dict(row)
    for key in keys:
        cell = row[key]
        sure = _confidence(cell, pages)
        if sure is None or sure >= _UNSURE:
            continue
        same = [r for r in readings if _like(r[0], cell.value or "") >= _SAME_NAME]
        ranked = sorted(
            (r for r in same if r[1] >= _SURE),
            key=lambda r: sum(s * _like(r[0], n) for n, s, _, _ in same),
            reverse=True,
        )
        # The same words with the initials elsewhere are no better spelling.
        if ranked and _letters(ranked[0][0]) != _letters(cell.value or ""):
            name, _, page, text = ranked[0]
            updated[key] = _changed(cell, name, page, text, NOTE_NAME)
    return updated


def _town(row: Row, pages: Pages, template: TemplateConfig) -> Row:
    key = template.address_parts.city if template.address_parts else ""
    cell = row.get(key)
    if cell is None or not cell.value:
        return row
    if not OTHER_SCRIPT.search(cell.reason or ""):
        return row
    seen: dict[str, dict[int, TranscribedText]] = defaultdict(dict)
    for index, texts in pages:
        for text in texts:
            if (
                text.asked_field == key
                and (text.model_confidence or 0.0) >= _CLEAR
                and re.fullmatch(r"[A-Za-z][A-Za-z. ]{3,}", text.value.strip())
            ):
                seen[compact_text(text.value)].setdefault(index, text)
    ranked = sorted(seen.items(), key=lambda s: -len(s[1]))
    if (
        not ranked
        or len(ranked[0][1]) < _TOWN_PAGES
        or (len(ranked) > 1 and len(ranked[1][1]) == len(ranked[0][1]))
        or ranked[0][0] == compact_text(cell.value)
    ):
        return row
    page, text = next(iter(ranked[0][1].items()))
    return {**row, key: _changed(cell, text.value.strip(), page, text, NOTE_TOWN)}


def _phone(row: Row, pages: Pages) -> Row:
    key = "mobile_no"
    cell = row.get(key)
    if cell is None or cell.value:
        return row
    for index, texts in pages:
        for text in texts:
            heading = f"{text.section} {text.label}"
            number = _NAMED_NUMBER.fullmatch(text.value)
            if (
                number
                and text.asked_field == key
                and (text.model_confidence or 0.0) >= _SURE
                and _PHONE.search(heading)
                and not _OTHER_PERSON.search(heading)
            ):
                return {**row, key: _changed(cell, number[1], index, text, NOTE_PHONE)}
    return row


def _changed(
    cell: FieldValue, value: str, page: int, text: TranscribedText, note: str
) -> FieldValue:
    before = f"; READ BEFORE: {cell.value}" if cell.value else ""
    return FieldValue(
        column_key=cell.column_key,
        value=value,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=[
            Evidence(
                region_id=f"surer:{page}:{cell.column_key}",
                page_index=page,
                bbox=text.value_box or text.piece,
                pdf_label=text.label or None,
                section_id=text.section or None,
            )
        ],
        reason=f"{note}: PLEASE CHECK{before}",
    )
