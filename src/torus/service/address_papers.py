"""The home address against the other papers of the file, as the last look at it.

Each step uses words that were read and only where another paper of the same file
supports it; a changed cell always asks for a check.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from torus.core.models import TranscribedText
from torus.readers.general_vlm.transcription import compact_text

if TYPE_CHECKING:
    from torus.service.one_home import Home

_SURE = 0.95
_CLEAR = 0.7
_UNSURE = 0.5
_LONG = 6
_PAPERS = 3
_MARK = re.compile(r"\W*(?:near|nr|opp|opposite|behind|beside)\b", re.IGNORECASE)
_PIN = re.compile(r"(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)")
# The bank's own address in a contract, and its printed words about an account.
_OF_BANK = re.compile(
    r"\b(?:in favou?r of|head office|registered office|corporate office)\b", re.I
)
_TOWN_LABEL = re.compile(r"\b(?:municipality|city|town|village|taluk)\b", re.I)
_PRINTED = re.compile(r"\b(?:account as on|debit|outstanding balance)\b", re.I)


def not_the_customers(label: str, section: str | None, value: str) -> bool:
    """An address answer that speaks of the bank, or only prints a clause."""
    return (
        _OF_BANK.search(f"{section or ''} {label} {value}") is not None
        or _PRINTED.search(value) is not None
    )


def compare_papers(home: Home) -> None:
    _town_of_most_papers(home)
    _typed_block(home)
    _third_inside_second(home)
    _town_in_second(home)
    _town_misread_as_area(home)
    _landmark_of_other_address(home)
    _landmark_of_report(home)
    _typed_spelling(home)


def _conf(text: TranscribedText) -> float:
    return text.model_confidence or 0.0


def _pieces(value: str) -> list[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


def _town_of_most_papers(home: Home) -> None:
    """No town, or an unsure one, and one town that three papers show clearly."""
    key = home.parts.city
    if home.value(key) and home.sure(key) >= _UNSURE:
        return
    told: dict[str, dict[int, TranscribedText]] = defaultdict(dict)
    for index, texts in home.pages:
        for text in texts:
            if (
                text.asked_field == key
                and _conf(text) >= 0.9
                and re.fullmatch(r"[A-Za-z .]{4,}", text.value.strip())
            ):
                told[compact_text(text.value)].setdefault(index, text)
    most = sorted(told.values(), key=len, reverse=True)
    if not most or len(most[0]) < _PAPERS:
        return
    if len(most) > 1 and len(most[1]) * 2 > len(most[0]):
        return
    index, text = next(iter(most[0].items()))
    if compact_text(text.value) == compact_text(home.value(key)):
        return
    # Papers are signed in the town of the branch: the home has to name it too.
    name = compact_text(text.value)
    if not any(
        name in compact_text(t.value)
        and (
            _TOWN_LABEL.search(f"{t.section} {t.label}")
            or (t.section and t.section in _own_sections(home, texts))
        )
        for _, texts in home.pages
        for t in texts
    ):
        return
    home.put(key, text.value, (index, text))


def _own_sections(home: Home, texts: Sequence[TranscribedText]) -> set[str]:
    """Where a paper gives the customer's own name, as sure as it can be read."""
    names = [home.value(k) for k in home.template.same_person_names]
    return {
        t.section
        for t in texts
        if t.asked_field in home.template.same_person_names
        and _conf(t) >= _CLEAR
        and any(n and home.alike(t.value, n) >= 0.8 for n in names)
    }


def _typed_block(home: Home) -> None:
    """A hardly readable form, and the same address typed row by row on a paper."""
    one, two, three = home.parts.lines[:3]
    if home.value(one) and (
        home.sure(one) >= _UNSURE or (home.row[one].reason or "").startswith("TAKEN")
    ):
        return
    own = [p for k in (two, three) for p in _pieces(home.value(k))]
    for index, texts in home.pages:
        rows: dict[str, list[TranscribedText]] = defaultdict(list)
        for text in texts:
            if "address" in text.section.lower() and _conf(text) >= _SURE:
                rows[text.section].append(text)
        for block in rows.values():
            start = next((i for i, t in enumerate(block) if home_number(t.value)), None)
            if start is None:
                continue
            words = [
                t
                for t in block[start + 1 : start + 4]
                if re.fullmatch(r"[A-Za-z][A-Za-z .\-]{3,}", t.value.strip())
            ]
            if not _like_house(home, block[start].value) or len(words) < 2:
                continue
            if not any(home.alike(w.value, p) >= 0.65 for w in words for p in own):
                continue
            home.put(one, block[start].value, (index, block[start]))
            lines = ", ".join(
                w.value.strip() for w in words if not _MARK.match(w.value)
            )
            home.put(two, lines, (index, words[0]))
            marks = [w.value.strip() for w in words if _MARK.match(w.value)]
            marks = marks or [p for p in _pieces(home.value(three)) if _MARK.match(p)]
            home.put(three, ", ".join(marks), home.row[three])
            pins = {m[0] for t in block[start:] if (m := _PIN.fullmatch(t.value))}
            if len(pins) == 1:
                home.put(home.parts.pin, pins.pop(), (index, block[start]))
            return


def _like_house(home: Home, number: str) -> bool:
    """The form has nearly this house number too, as far as it can be read."""
    page = home.page(home.parts.lines[1])
    digits = re.sub(r"\D", "", number)
    return any(
        home.alike(re.sub(r"\D", "", t.value), digits) >= 0.6
        for index, texts in home.pages
        if index == page
        for t in texts
        if t.asked_field == home.parts.lines[0]
    )


def home_number(value: str) -> bool:
    return re.fullmatch(r"(?:no\W*)?\d+(?:[/-]\w+)*", value.strip(), re.I) is not None


def _third_inside_second(home: Home) -> None:
    """Line 2 holds the whole address although its area also stands in line 3."""
    two, three = home.parts.lines[1:3]
    pieces, areas = _pieces(home.value(two)), _pieces(home.value(three))
    if len(pieces) < 3 or not areas:
        return
    for at, piece in enumerate(pieces[1:], start=1):
        start = compact_text(piece)[: len(compact_text(areas[0]))]
        if home.alike(start, areas[0]) >= _CLEAR:
            home.put(two, ", ".join(pieces[:at]), home.row[two])
            return


def _town_in_second(home: Home) -> None:
    """ "Ward No. 7, Samplur nagar": the town is no part of the street."""
    two, town = home.parts.lines[1], home.value(home.parts.city)
    pieces = _pieces(home.value(two))
    rest = [p for p in pieces if home.alike(p, town) < 0.75]
    if town and rest and len(rest) < len(pieces):
        home.put(two, ", ".join(rest), home.row[two])


def _town_misread_as_area(home: Home) -> None:
    """Line 3 is only the town with letters misread: the area, or nothing."""
    three, town = home.parts.lines[2], home.value(home.parts.city)
    value = home.value(three)
    if (
        not town
        or "," in value
        or len(compact_text(value)) < _LONG
        or compact_text(value) == compact_text(town)
        or not _CLEAR <= home.alike(value, town) < 1
        or abs(len(compact_text(value)) - len(compact_text(town))) > _PAPERS
        or home.sure(three) >= _SURE
    ):
        return
    for index, texts in home.pages:
        for text in texts:
            name = compact_text(text.value)
            if (
                text.asked_field != three
                or _conf(text) < 0.65
                or len(name) < _LONG
                or name == compact_text(text.label)
            ):
                continue
            again = {
                i
                for i, others in home.pages
                for t in others
                if name in compact_text(t.value)
            }
            if len(again) > 1 and home.alike(text.value, town) < _UNSURE:
                home.put(three, text.value, (index, text))
                return
    home.clear(three)


def _landmark_of_other_address(home: Home) -> None:
    """Line 3 from another page, where the page of line 1 has it for a shop."""
    one, _, three = home.parts.lines[:3]
    page, value = home.page(one), compact_text(home.value(three))
    if page is None or home.page(three) in (None, page) or len(value) < _LONG:
        return
    door = home.door(one)
    for index, texts in home.pages:
        for text in texts:
            if (
                index == page
                and text.asked_field == one
                and value in compact_text(text.value)
                and compact_text(text.value) != value
                and (door is None or door not in compact_text(text.value))
                and _MARK.match(text.value)
            ):
                home.clear(three)
                return


def _landmark_of_report(home: Home) -> None:
    """ "Rose House, Near Lake Junction, ..." of a visit to this same house."""
    one, _, three = home.parts.lines[:3]
    first, last = home.value(one), home.value(three)
    if len(compact_text(first)) < _LONG or any(_MARK.match(p) for p in _pieces(last)):
        return
    for _index, texts in home.pages:
        for text in texts:
            pieces = _pieces(text.value)
            if (
                _conf(text) >= 0.9
                and str(text.asked_field).startswith("address")
                and len(pieces) > 1
                and home.alike(pieces[0], first) >= 0.9
                and _MARK.match(pieces[1])
                and len(pieces[1]) <= 50
            ):
                line = ", ".join(filter(None, [last, pieces[1]]))
                home.put(three, line, home.row[three])
                return


def _typed_spelling(home: Home) -> None:
    """A handwritten area, and two typed papers that show this house with it."""
    one, two, three = home.parts.lines[:3]
    door, pieces = home.door(one), _pieces(home.value(three))
    if door is None or not pieces or _MARK.match(pieces[0]):
        return
    street = compact_text(_pieces(home.value(two))[-1]) if home.value(two) else ""
    told: dict[str, set[int]] = defaultdict(set)
    for index, texts in home.pages:
        for text in texts:
            parts = _pieces(text.value)
            if _conf(text) < 0.9 or len(parts) < _PAPERS or door not in _door_of(parts):
                continue
            for before, piece in zip(parts, parts[1:], strict=False):
                name = re.sub(r"[\W\d]+$", "", piece)
                if (
                    len(street) >= _LONG
                    and home.alike(before, street) >= 0.85
                    and name.isupper() == pieces[0].isupper()
                    and 0.6 <= home.alike(name, pieces[0]) < 1
                ):
                    told[name].add(index)
    if len(told) == 1 and len(next(iter(told.values()))) > 1:
        name = next(iter(told))
        home.put(three, ", ".join([name, *pieces[1:]]), home.row[three])


def _door_of(parts: Sequence[str]) -> set[str]:
    return set(re.findall(r"\d+(?:/\w+)*", parts[0]))
