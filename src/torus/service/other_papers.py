"""Values that another paper of the file shows more clearly than the chosen one.

The last look at the borrower's row. Every value is one that was read, and a changed
cell always asks for a check. Nothing is changed without the support named in each
step: a label, a kind of paper, or the same value on several pages.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from datetime import date
from difflib import SequenceMatcher
from typing import Protocol

from torus.config.schemas import TemplateConfig
from torus.core.models import Evidence, FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.answers import edit_distance
from torus.mapping.english import in_english_letters
from torus.readers.general_vlm.transcription import compact_text
from torus.validate.format import date_parts

_SURE = 0.9
_PAGES = 3
_DAYS = 60  # a loan is signed soon after it was sanctioned
_BIRTH = re.compile(r"birth|\bd\.?o\.?b\b", re.IGNORECASE)
_BIRTH_DAY = re.compile(r"\d{1,2}[ ./-]\d{1,2}[ ./-]\d{4}(?!\d)")
_SAVINGS = re.compile(
    r"\W*S\.?\s?B\.?\s*(?:a/?c)?\s*(?:no)?[\s.:\-]*(\d{9,16})\W*", re.I
)
_OTHERS = re.compile(r"\W*others?\s*\([^)]*specify[^)]*\)\W*(\w.{3,})", re.IGNORECASE)
_FORM_PAGES = 2
_MISREAD = 2  # digits of a landline
_THEIRS, _NOT_THEIRS = 0.8, 0.6  # likeness of two names
_LOAN_NOTES = ("application_form", "sanction_letter", "approval_memo")
_PRINTED = re.compile(r"\.{4,}|^\s*\d\.\s.*\.\s*$")


class PaperTexts(Protocol):
    """One page as it was read (``SavedPage``)."""

    @property
    def index(self) -> int: ...
    @property
    def page_type(self) -> str | None: ...
    @property
    def texts(self) -> Sequence[TranscribedText]: ...


class _Papers:
    def __init__(self, row: Row, pages: Sequence[PaperTexts]) -> None:
        self.row, self.pages = dict(row), pages

    def texts(self, *kinds: str) -> Iterator[tuple[PaperTexts, TranscribedText]]:
        for page in self.pages:
            if not kinds or page.page_type in kinds:
                for text in page.texts:
                    yield page, text

    def value(self, key: str) -> str:
        return str(self.row[key].value or "") if key in self.row else ""

    def put(
        self, key: str, value: str, page: PaperTexts, text: TranscribedText
    ) -> None:
        self.row[key] = FieldValue(
            column_key=key,
            value=value,
            status=FieldStatus.NEEDS_REVIEW,
            confidence=self.row[key].confidence,
            evidence=[
                Evidence(
                    region_id=f"paper:{page.index}:{key}",
                    page_index=page.index,
                    bbox=text.value_box or text.piece,
                    pdf_label=text.label or None,
                    localization_method=None,
                    section_id=text.section or None,
                )
            ],
            reason=f"SHOWN MORE CLEARLY ON PAGE {page.index + 1}; "
            f"BEFORE: {self.value(key) or 'EMPTY'}",
        )


def from_other_papers(
    rows: Sequence[Row], pages: Sequence[PaperTexts], template: TemplateConfig
) -> list[Row]:
    if not rows:
        return []
    papers = _Papers(rows[0], pages)
    for key, step in (
        ("dob", _birth_on_many_pages),
        ("savings_account_no", _savings_on_sanction),
        ("business_type", _written_beside_others),
        ("business_type", _spelled_elsewhere),
        ("nature_of_facility_docs", _known_kind_of_loan),
        ("sanction_date", _sanctioned_before_papers),
        ("mobile_no", _mobile_of_the_form),
        ("landline_no", _landline_as_asked),
    ):
        if key in papers.row:
            step(papers, key, template)
    return [papers.row, *rows[1:]]


def without_others_ration_card(
    rows: Sequence[Row], pages: Sequence[PaperTexts], template: TemplateConfig
) -> list[Row]:
    """The family card of a guarantor says nothing about the borrower."""
    key = "ration_card"
    if not rows or key not in rows[0] or not rows[0][key].value:
        return list(rows)
    names = set(template.same_person_names)
    used = {seen.page_index for seen in rows[0][key].evidence}
    on_card = [
        in_english_letters(text.value)
        for page in pages
        if page.index in used
        for text in page.texts
        if text.asked_field in names
    ]

    def like(row: Row) -> float:
        own = [str(row[name].value) for name in names if name in row]
        return max((_alike(a, b) for a in own for b in on_card), default=0.0)

    first, *others = rows
    if like(first) >= _NOT_THEIRS or max(map(like, others), default=0.0) < _THEIRS:
        return list(rows)
    empty = FieldValue(
        column_key=key,
        value=None,
        status=FieldStatus.NOT_FOUND,
        confidence=0.0,
        reason=f"THE CARD OF ANOTHER PERSON: {first[key].value}",
    )
    return [{**first, key: empty}, *others]


def _alike(left: str, right: str) -> float:
    return SequenceMatcher(None, left.casefold(), right.casefold()).ratio()


def _mobile_of_the_form(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """The number on the application form stays first; one from elsewhere is second."""
    second = "mobile_no_1"
    if second not in papers.row:
        return
    places: list[set[int]] = []
    for number in (_digits(papers.value(key)), _digits(papers.value(second))):
        if len(number) != 10:
            return
        places.append(
            {
                page.index
                for page, text in papers.texts("application_form")
                if _digits(text.value) == number and _sure(text) >= _SURE
            }
        )
    if not places[0] and len(places[1]) >= _FORM_PAGES:
        one, two = papers.row[key], papers.row[second]
        papers.row[key] = two.model_copy(update={"column_key": key})
        papers.row[second] = one.model_copy(update={"column_key": second})


def _landline_as_asked(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """A number never read as the landline does not replace the one that was."""
    now = _digits(papers.value(key))
    asked = {
        _digits(text.value): (page, text)
        for page, text in papers.texts("application_form")
        if text.asked_field == key and _sure(text) >= _SURE
    }
    if not now or len(asked) != 1:
        return
    number, (page, text) = next(iter(asked.items()))
    given = any(
        text.asked_field == key and _digits(text.value) == now
        for _, text in papers.texts()
    )
    # Of another length it is the same number with its STD code, or another telephone.
    alike = len(number) == len(now) and 0 < edit_distance(number, now) <= _MISREAD
    if alike and not given:
        papers.put(key, text.value.strip(), page, text)


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)[-10:]


def _sure(text: TranscribedText) -> float:
    return text.model_confidence or 0.0


def _birth_on_many_pages(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """One date of birth, labelled so, on three pages; the chosen one on fewer."""
    seen: dict[tuple[int, int, int], dict[int, tuple[PaperTexts, TranscribedText]]]
    seen = defaultdict(dict)
    for page, text in papers.texts():
        found = _BIRTH_DAY.match(text.value.strip())
        if (
            found is not None
            and _sure(text) >= _SURE
            and _BIRTH.search(f"{text.section} {text.label}")
            and (day := date_parts(found[0])) is not None
        ):
            seen[day].setdefault(page.index, (page, text))
    now = date_parts(papers.value(key))
    if not seen:
        return
    day, places = max(seen.items(), key=lambda item: len(item[1]))
    others = [len(at) for other, at in seen.items() if other != day]
    if day == now or len(places) < _PAGES or max(others, default=0) * 2 > len(places):
        return
    page, text = next(iter(places.values()))
    year = re.split(r"[ ./-]", text.value.strip())[2][:4]
    papers.put(key, f"{day[0]:02d}/{day[1]:02d}/{year}", page, text)


def _savings_on_sanction(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """ "SB 912345678" noted on a sanction paper, where no account was found."""
    if papers.value(key):
        return
    found = {
        match[1]: (page, text)
        for page, text in papers.texts("sanction_letter")
        if (match := _SAVINGS.fullmatch(text.value.strip()))
    }
    if len(found) == 1:
        number, (page, text) = next(iter(found.items()))
        papers.put(key, number, page, text)


def _written_beside_others(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """ "Others (pls. specify) tea stall": words written by hand beat a ticked word."""
    if len(papers.value(key).split()) > 1:
        return
    for page, text in papers.texts("application_form"):
        if text.asked_field == key and (match := _OTHERS.fullmatch(text.value)):
            papers.put(key, match[1].strip(), page, text)
            return


def _spelled_elsewhere(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """The same words, a few letters apart, read surely on two other pages."""
    now = papers.value(key)
    own = compact_text(now)
    if len(now.split()) < 2 or not papers.row[key].evidence:
        return
    here = papers.row[key].evidence[0].page_index
    told: dict[str, dict[int, tuple[PaperTexts, TranscribedText]]] = defaultdict(dict)
    for page, text in papers.texts():
        name = compact_text(text.value)
        if (
            page.index != here
            and _sure(text) >= _SURE
            and len(text.value.split()) == len(now.split())
            and 0 < edit_distance(name, own) <= len(own) // 4
        ):
            told[name].setdefault(page.index, (page, text))
    often = [places for places in told.values() if len(places) > 1]
    if len(often) == 1:
        page, text = next(iter(often[0].values()))
        papers.put(key, text.value.strip(), page, text)


def _known_kind_of_loan(papers: _Papers, key: str, template: TemplateConfig) -> None:
    """A printed line of the form is no answer; a noted kind of loan is one.

    A note is often faint: read unsurely, it counts when a second page names it too.
    """
    if not _PRINTED.search(papers.value(key)):
        return
    known = {compact_text(name) for name in template.known_facilities}
    for page, text in papers.texts(*_LOAN_NOTES):
        note = text.value.strip()
        if compact_text(note) not in known:
            continue
        named = re.compile(rf"\b{re.escape(note)}\b", re.IGNORECASE)
        if _sure(text) >= _SURE or any(
            other.index != page.index and named.search(again.value)
            for other, again in papers.texts(*_LOAN_NOTES)
        ):
            papers.put(key, note, page, text)
            return


def _day(value: str) -> date | None:
    parts = date_parts(value.strip(" .,"))
    if parts is None:
        return None
    day, month, year = parts
    try:
        return date(year if year > 99 else 2000 + year, month, day)
    except ValueError:
        return None


def _sanctioned_before_papers(papers: _Papers, key: str, _: TemplateConfig) -> None:
    """The date on top of the sanction paper, a few weeks before the loan papers.

    Without any date so far: the one "dated ..." of the bank's letters.
    """
    now = _day(papers.value(key))
    found: dict[date, tuple[PaperTexts, TranscribedText]] = {}
    for page, text in papers.texts("sanction_letter"):
        label = compact_text(text.label or text.section)
        if (day := _day(text.value)) is None or _sure(text) < _SURE:
            continue
        if now is None:
            # Below the name of another paper it is the date of that one.
            fits = label == "dated" and compact_text(text.section) in ("", "dated")
        else:
            soon = 0 < (now - day).days <= _DAYS
            fits = soon and label == "date" and text.asked_field == key
        if fits:
            found.setdefault(day, (page, text))
    if len(found) == 1:
        day, (page, text) = next(iter(found.items()))
        papers.put(key, f"{day:%d/%m/%Y}", page, text)
