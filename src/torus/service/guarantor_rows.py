"""A row of its own for each guarantor and co-applicant whom the papers name.

The borrower's row leaves out what belongs to other people. The client's Excel has a
row for each of them as well. Only a name that stands under a printed heading such as
"Guarantor 1" or "From (Guarantor)" makes a row: a heading that names both borrower and
guarantor says nothing, and neither does a signature. A person checks every cell.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from torus.config.schemas import TemplateConfig
from torus.core.models import Evidence, FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.english import OTHER_SCRIPT, in_english_letters
from torus.mapping.rows import PlannedRow

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

NOTE = "READ UNDER THE HEADING OF A GUARANTOR OR CO-APPLICANT: PLEASE CHECK"
_ROLE, _GENDER = "customer_type", "gender"
_GUARANTOR = re.compile(r"\bguarantors?\b|\bguaranteed by\b", re.IGNORECASE)
_GUARANTEE = re.compile(
    r"^\W*(?:agreement|deed|letter) of guarantee\W*$", re.IGNORECASE
)
_EXECUTED = re.compile(r"guarantee agreement.*executed by", re.IGNORECASE | re.DOTALL)
_BORROWERS = re.compile(r"^\W*borrowers?\W*$", re.IGNORECASE)
_SECOND = re.compile(r"^\W*[2-9]\W*$")
_TWO_NAMES = re.compile(r"\s*(?:&|\band\b)\s*", re.IGNORECASE)
# Words of an office, and the state's guarantee scheme (CGTMSE): no person.
_NO_PERSON = re.compile(
    r"\b(?:manager|officer|bank|branch|hospital|company|limited|ltd|borrower|guarantors?)\b"
    r"|\bc\.?g\.?\w{0,2}\W?m\.?s\.?e\b",
    re.IGNORECASE,
)
_JOINT = re.compile(r"\bco-?\s?(?:applicant|borrower)", re.IGNORECASE)
# Headings of several roles at once, of relatives, and places where only a hand signs.
_NOT_A_NAME = re.compile(
    r"signature|signed|famil|heir|relation|nominee|witness|dated|consent|whereof"
    r"|(?<!co-)(?<!co)(?<!co )\b(?:borr?o?wer|applicant)",
    re.IGNORECASE,
)
_MARK = re.compile(r"^\s*(?:[\u2460-\u2473]|\(?\d{1,2}\s?[).])\s*")
_RELATION = re.compile(
    r"\b(?:(?P<m>s)|(?P<f>[wd]))\s?/\s?[o0]\b"
    r"|\b(?:(?P<m2>son)|(?P<f2>wife|daughter)) of\b",
    re.IGNORECASE,
)
_ANY_RELATION = re.compile(r"^\W*[a-z]\s?/\s?[o0]\b", re.IGNORECASE)
_TITLE = re.compile(
    r"^(?:(?:by|of|mr|mrs|ms|smt|shri|sri|thiru|m/s)\b[\s./]*)+", re.IGNORECASE
)
_PIN = re.compile(r"(?<!\d)[1-9]\d{2}\s?\d{3}(?!\d)")
_SURE = 0.3  # one reading of a name that makes a row by itself
_IN_AGREEMENT = 0.6  # the borrower's name stands in the same agreement
_SAME = 0.74
_SAME_PLACE = 0.6  # the same heading of one page, read twice
_LIKE_CUSTOMER = 0.62
_SAME_SPELLING = 0.9
_SAME_WORD = 0.55
_WORD = 3  # shorter ones are initials
_LETTERS = 4
_LONGEST = 40


@dataclass
class _Person:
    """One guarantor: each reading of the name, and the address blocks beside it."""

    role: str
    names: list[tuple[float, str, int, TranscribedText]] = field(default_factory=list)
    genders: list[tuple[str, int, TranscribedText]] = field(default_factory=list)
    blocks: list[dict[str, tuple[int, TranscribedText]]] = field(default_factory=list)

    @property
    def best(self) -> tuple[float, str, int, TranscribedText]:
        """The surest reading, in English if there is one, and with its initials."""
        english = [n for n in self.names if not OTHER_SCRIPT.search(n[3].value)]
        names = english or self.names
        surest = max(names, key=lambda n: n[0])
        fuller = [
            n
            for n in names
            if _initials(n[1])
            and not _initials(surest[1])
            and _alike(n[1], surest[1], _SAME_SPELLING)
        ]
        return max(fuller, key=lambda n: n[0], default=surest)

    @property
    def sure(self) -> float:
        return max(n[0] for n in self.names)


def add_guarantor_rows(
    rows: Sequence[Row],
    planned: Sequence[PlannedRow],
    pages: Pages,
    template: TemplateConfig,
) -> tuple[list[Row], list[PlannedRow]]:
    """The same rows, then one for each other person of the loan."""
    if not template.other_roles or not rows:
        return list(rows), list(planned)
    names = [k for k in template.same_person_names if k in rows[0]]
    customer = [v for k in names if (v := rows[0][k].value)]
    # A name unlike the customer's in the same row may be the guarantor's own.
    customer = [n for n in customer if _alike(n, customer[0], _LIKE_CUSTOMER)]
    if not customer:
        return list(rows), list(planned)
    people: list[_Person] = []
    for person in _people(pages, template, customer):
        _read_elsewhere(person, pages, template, customer)
        papers = {at for sure, _, at, _ in person.names if sure >= _least(template)}
        known = any(_alike(person.best[1], p.best[1]) for p in people)
        if (person.sure >= _SURE or len(papers) > 1) and not known:
            people.append(person)
    new = [_row(person, rows[0], template) for person in people]
    first = 1 + max((p.person_index or 0 for p in planned), default=0)
    plans = [
        PlannedRow(person_index=first + n, person_role=p.role, address_group=None)
        for n, p in enumerate(people)
    ]
    return [*rows, *new], [*planned, *plans]


def _people(
    pages: Pages, template: TemplateConfig, customer: Sequence[str]
) -> list[_Person]:
    people: list[_Person] = []
    for index, texts in pages:
        for role, name, text, after in [
            *_named(texts, template),
            *_beside_the_customer(texts, template, customer),
        ]:
            sure = text.model_confidence or 0.0
            if any(_alike(name, own, _LIKE_CUSTOMER) for own in customer):
                continue
            person = next(
                (p for p in people if _is_one(p, name, index, text)),
                None,
            )
            if person is None:
                person = _Person(role)
                people.append(person)
            person.names.append((sure, name, index, text))
            for source in (text, *after):
                relation = _RELATION.search(source.value)
                if relation:
                    male = relation["m"] or relation["m2"]
                    person.genders.append(("Male" if male else "Female", index, source))
                    break
            block = _address(after, template)
            if block:
                person.blocks.append({k: (index, t) for k, t in block.items()})
    return people


def _least(template: TemplateConfig) -> float:
    return template.keep_doubtful_from or 0.0


def _read_elsewhere(
    person: _Person, pages: Pages, template: TemplateConfig, customer: Sequence[str]
) -> None:
    """The same name, read surely on another paper, confirms one that is hard to read.

    It also brings the better spelling, and the address that stands beside it there.
    """
    under_heading = [name for _, name, _, _ in person.names]
    for index, texts in pages:
        for at, text in enumerate(texts):
            name = _name(text.value)
            if (
                name is None
                or text.asked_field not in template.same_person_names
                or (text.model_confidence or 0.0) < _IN_AGREEMENT
                or not any(_alike(name, n) for n in under_heading)
                or any(_alike(name, own, _LIKE_CUSTOMER) for own in customer)
            ):
                continue
            person.names.append((text.model_confidence or 0.0, name, index, text))
            block = _address(_following(texts, at, template), template)
            if block:
                person.blocks.append({k: (index, t) for k, t in block.items()})


def _is_one(person: _Person, name: str, page: int, text: TranscribedText) -> bool:
    numbered = _MARK.match(text.value) is not None
    return any(
        _alike(
            name,
            other,
            _SAME_PLACE
            if (at, _place(seen)) == (page, _place(text)) and not numbered
            else _SAME,
        )
        for _, other, at, seen in person.names
    )


def _beside_the_customer(
    texts: Sequence[TranscribedText], template: TemplateConfig, customer: Sequence[str]
) -> Iterator[tuple[str, str, TranscribedText, list[TranscribedText]]]:
    """ "A. One & B. Two" in the customer's place: the other one took the loan too."""
    role = template.other_roles.get("co-applicant")
    for text in texts if role else ():
        two = _TWO_NAMES.split(text.value)
        if text.asked_field not in template.same_person_names or len(two) != 2:  # noqa: PLR2004
            continue
        names = [_name(part) for part in two]
        own = [
            name is not None and any(_alike(name, c, _LIKE_CUSTOMER) for c in customer)
            for name in names
        ]
        other = names[own.index(False)] if own.count(True) == 1 else None
        if role and other:
            yield role, other, text, []


def _named(
    texts: Sequence[TranscribedText], template: TemplateConfig
) -> Iterator[tuple[str, str, TranscribedText, list[TranscribedText]]]:
    """Role, name and the texts that follow the name in the same section."""
    names = set(template.same_person_names)
    listed: str | None = None  # the role of a numbered list that runs on
    agreement = any(_GUARANTEE.match(v) for t in texts for v in (t.value, t.section))
    for at, text in enumerate(texts):
        marked = _MARK.match(text.value) is not None
        role = _role(text, template)
        if text.asked_field not in names:
            continue
        if role is None and marked:
            role = listed
        if role is None and agreement and _in_agreement(text):
            role = template.other_roles.get("guarantor")
        listed = role if marked else None
        name = _name(text.value)
        if role is None or name is None:
            continue
        yield role, name, text, _following(texts, at, template)


def _following(
    texts: Sequence[TranscribedText], at: int, template: TemplateConfig
) -> list[TranscribedText]:
    """What stands below a name in its own block, up to the next name."""
    after: list[TranscribedText] = []
    for other in texts[at + 1 :]:
        if _place(other) != _place(texts[at]) or (
            other.asked_field in template.same_person_names
            and _name(other.value) is not None
        ):
            break
        after.append(other)
    return after


def _in_agreement(text: TranscribedText) -> bool:
    """On the page of a guarantee agreement only its parties are named."""
    return (text.model_confidence or 0.0) >= _IN_AGREEMENT and not _NOT_A_NAME.search(
        f"{text.section} {text.label}"
    )


def _place(text: TranscribedText) -> str:
    """The heading a block stands under; "Address of the Guarantor" belongs to it."""
    heading = text.section or text.label
    return (
        "guarantor"
        if re.search(r"(?:name|address).*guarantor", heading, re.I)
        else (heading.casefold())
    )


def _role(text: TranscribedText, template: TemplateConfig) -> str | None:
    heading = f"{text.section} {text.label}"
    if _BORROWERS.match(text.section) and _SECOND.match(text.label):
        return template.other_roles.get("co-applicant")
    if _EXECUTED.search(heading):
        return template.other_roles.get("guarantor")
    if _NOT_A_NAME.search(heading):
        return None
    if _GUARANTOR.search(heading) or (
        _GUARANTEE.match(text.section)
        and (text.model_confidence or 0.0) >= _IN_AGREEMENT
    ):
        return template.other_roles.get("guarantor")
    if _JOINT.search(heading):
        return template.other_roles.get("co-applicant")
    return None


def _name(value: str) -> str | None:
    """The person's own name, without number, title, relation and address."""
    text = _MARK.sub("", in_english_letters(value)).strip()
    relation = _RELATION.search(text)
    text = _TITLE.sub("", text[: relation.start()] if relation else text)
    text = re.split(r"[,(\n]", text)[0].replace(" - ", " ").strip(" .:-")
    letters = re.sub(r"[^A-Za-z]", "", text)
    if (
        len(letters) < _LETTERS
        or len(text) > _LONGEST
        or re.search(r"[\d&;@]", text)
        or not re.search(r"[A-Za-z]{3}", text)
        or _NO_PERSON.search(text)
    ):
        return None
    return text


def _alike(left: str, right: str, least: float = _SAME) -> bool:
    """One person, also with other initials; a shared family name is not enough."""
    one, two = _long_words(left), _long_words(right)
    if not one or not two or _ratio("".join(one), "".join(two)) < least:
        return False
    if min(len(one), len(two)) == 1:
        return True
    shorter, longer = sorted((one, two), key=len)
    return all(max(_ratio(a, b) for b in longer) >= _SAME_WORD for a in shorter)


def _long_words(name: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", name.casefold()) if len(w) >= _WORD]


def _initials(name: str) -> int:
    return sum(len(w) < _WORD for w in re.findall(r"[a-z]+", name.casefold()))


def _ratio(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio()


def _place_words(value: str) -> str:
    """An address line without the person's name and father's name before it."""
    relation = _RELATION.search(value) or _ANY_RELATION.search(value)
    if relation:
        value = value[relation.end() :].partition(",")[2]
    return value.strip(" ,.")


def _address(
    texts: Sequence[TranscribedText], template: TemplateConfig
) -> dict[str, TranscribedText]:
    parts = template.address_parts
    if parts is None:
        return {}
    found: dict[str, TranscribedText] = {}
    for text in texts:
        key = text.asked_field
        if (
            key not in {*parts.lines, parts.city, parts.state, parts.pin}
            or (text.model_confidence or 0.0) < (template.keep_doubtful_from or 0.0)
            or not _place_words(text.value)
            or (key == parts.pin and not _PIN.search(text.value))
        ):
            continue
        now = found.get(key)
        if now is None or (now.model_confidence or 0.0) < (
            text.model_confidence or 0.0
        ):
            found[key] = text
    lines: list[TranscribedText] = []
    for text in [found.pop(k) for k in parts.lines if k in found]:
        if all(text.value != line.value for line in lines):
            lines.append(text)
    return {**dict(zip(parts.lines, lines, strict=False)), **found}


def _row(person: _Person, first: Row, template: TemplateConfig) -> Row:
    """The loan's own columns as on the first row, then what is this person's."""
    row: Row = {
        key: FieldValue(
            column_key=key, value=None, status=FieldStatus.NOT_FOUND, confidence=0.0
        )
        for key in first
    }
    _, name, page, text = person.best
    own, *others = [k for k in reversed(template.same_person_names) if k in row]
    for key in others:
        row[key] = first[key]

    def put(key: str, value: str, page: int, text: TranscribedText) -> None:
        if key in row:
            row[key] = FieldValue(
                column_key=key,
                value=value,
                status=FieldStatus.NEEDS_REVIEW,
                confidence=0.0,
                evidence=[_shown(key, page, text)],
                reason=NOTE,
            )

    put(own, name, page, text)
    put(_ROLE, person.role, page, text)
    if len({g for g, _, _ in person.genders}) == 1:
        put(_GENDER, *person.genders[0])
    if person.blocks:
        block = max(
            person.blocks,
            key=lambda b: sum(t.model_confidence or 0.0 for _, t in b.values()),
        )
        for key, (at, part) in block.items():
            value = _place_words(in_english_letters(part.value))
            pin = template.address_parts and key == template.address_parts.pin
            found = _PIN.search(value) if pin else None
            put(key, found[0].replace(" ", "") if found else value, at, part)
    return row


def _shown(key: str, page: int, text: TranscribedText) -> Evidence:
    return Evidence(
        region_id=f"guarantor:{page}:{key}",
        page_index=page,
        bbox=text.value_box or text.piece,
        pdf_label=text.label or None,
        section_id=text.section or None,
    )
