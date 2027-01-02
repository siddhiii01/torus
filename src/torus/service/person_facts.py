"""The customer's gender from what a paper writes beside their own name.

"Mr", "Smt", "S/o" and "W/o" say it as surely as a ticked box, but only directly
beside the customer's name: the same words stand beside guarantors and relatives.
Always for a person to check.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import TemplateConfig
from torus.core.models import Evidence, FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.readers.general_vlm.transcription import compact_text

_KEY = "gender"
_CUSTOMER = "customer_name"
_SURE = 0.6
_SAME = 0.8
_LONG = 5
_TITLES = re.compile(
    r"(?<![\w/.])(?:(?P<f>smt|shrimati|selvi|kumari|mrs|miss)|(?P<m>mr|shri))\b"
    r"(?!\s*\.?\s*/)[\s.:]*(?P<name>[a-z][a-z .]+)",
    re.IGNORECASE,
)
_RELATIONS = re.compile(
    r"(?P<name>[a-z][a-z .]*[a-z])[\s.,(]*\b(?:(?P<f>[dw])|(?P<m>s))\s?/\s?o\b",
    re.IGNORECASE,
)
_RELATION_ONLY = re.compile(r"\W*(?:(?P<f>[dw])|(?P<m>s))\s?/\s?o\b", re.IGNORECASE)
NOTE = "FROM THE TITLE OR RELATION BESIDE THE NAME: PLEASE CHECK"


def fill_gender(
    rows: Sequence[Row],
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    template: TemplateConfig,
) -> list[Row]:
    """An empty gender, or one that no two papers show, as the papers address them."""
    if not rows or _KEY not in rows[0]:
        return list(rows)
    names = [rows[0][k].value for k in template.same_person_names if k in rows[0]]
    told = _told(pages, [n for n in names if n and len(compact_text(n)) >= _LONG])
    if len(told) != 1:
        return list(rows)
    gender, found = next(iter(told.items()))
    now = rows[0][_KEY]
    if now.value == gender:
        return list(rows)
    shown = {e.page_index for e in now.evidence}
    if now.value and (len(shown) > 1 or len(found) <= len(shown)):
        return list(rows)
    page, text = next(iter(found.items()))
    note = f"{NOTE}; READ AS: {now.value}" if now.value else NOTE
    cell = FieldValue(
        column_key=_KEY,
        value=gender,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=[_shown(page, text)],
        reason=note,
    )
    return [{**r, _KEY: cell} if r[_KEY].value == now.value else r for r in rows]


def _told(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]], names: Sequence[str]
) -> dict[str, dict[int, TranscribedText]]:
    told: dict[str, dict[int, TranscribedText]] = {}
    for index, texts in pages:
        sure: list[TranscribedText] = []
        for t in texts:
            again = sure and (sure[-1].value, sure[-1].label) == (t.value, t.label)
            if (t.model_confidence or 0.0) >= _SURE and not again:
                sure.append(t)
        # A title and a relation are often answers of their own beside the name.
        beside = [f"{a.value} {b.value}" for a, b in zip(sure, sure[1:], strict=False)]
        for name, text in zip(sure, sure[1:], strict=False):
            hit = _RELATION_ONLY.match(text.value)
            if hit and name.asked_field == _CUSTOMER and name.label + name.section:
                gender = "Female" if hit["f"] else "Male"
                told.setdefault(gender, {}).setdefault(index, text)
        for text, words in zip(sure, [*beside, ""], strict=False):
            for line in (text.value, words):
                for gender in _said(line, names):
                    told.setdefault(gender, {}).setdefault(index, text)
    return told


def _said(line: str, names: Sequence[str]) -> set[str]:
    found = set()
    for pattern, at_start in ((_TITLES, True), (_RELATIONS, False)):
        for hit in pattern.finditer(line):
            if at_start and line[: hit.start()].rstrip().endswith("/"):
                continue  # "Mr / Mrs": a printed choice, not an answer
            if any(_is_name(hit["name"], name, at_start=at_start) for name in names):
                found.add("Female" if hit["f"] else "Male")
    return found


def _is_name(words: str, name: str, *, at_start: bool) -> bool:
    """The words next to the title or relation are this name, and not only in part."""
    parts = words.replace(".", ". ").split()
    for count in range(1, min(len(parts), 6) + 1):
        own = " ".join(parts[:count] if at_start else parts[-count:])
        ratio = SequenceMatcher(None, compact_text(own), compact_text(name)).ratio()
        if ratio >= _SAME:
            return True
    return False


def _shown(page: int, text: TranscribedText) -> Evidence:
    return Evidence(
        region_id=f"gender:{page}",
        page_index=page,
        bbox=text.value_box or text.piece,
        pdf_label=text.label or None,
        section_id=text.section or None,
    )
