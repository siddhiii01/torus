"""Whose value it is: the customer's, or another person's or firm's in the same file.

Loan files hold the guarantor's card, the father's details, the opinion of two
neighbours and bills of a shop. Each rule compares what is written on the page with
the customer's name or with the heading above the value; only with --ask-fields.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import TemplateConfig
from torus.core.models import TranscribedText
from torus.mapping.answers import edit_distance
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

_LIKE = 0.75
_WHOLE_NAME = 8  # letters of a name that is compared without its spaces
_SURE = 0.95
_WITNESSES = 2
_LETTERS = re.compile(r"[A-Za-z]{4,}")
_RELATIVE_LABEL = re.compile(
    r"father|mother|husband|spouse|guardian|[swdh]\s*/\s*o\b", re.IGNORECASE
)
_RELATIVE_VALUE = re.compile(r"^\W*[swdhn]\s*/\s*o\b\W*(.+)", re.IGNORECASE)
_FAMILY_CARD = re.compile(r"household|ration|family card|head of (?:the )?family", re.I)
_REFERENCE = re.compile(
    r"name(?:/s)? and address(?:/?es)? of the (?:person|firm)", re.IGNORECASE
)
_WEBSITE = re.compile(r"\b(?:website|web site|fax)\b", re.IGNORECASE)
_OFFICE = re.compile(
    r"\b(?:issuing|divisional|regional|registered|regd|head|branch) office\b",
    re.IGNORECASE,
)
_BANK_CODE = re.compile(r"\bifsc\b", re.IGNORECASE)
_CONTACT_CHECKS = frozenset({"indian_mobile", "std_code", "email", "indian_landline"})
_PART_OF_NUMBER = 8
_LONG_NUMBER = re.compile(r"\d{12,}")
_APPLICANT = re.compile(r"\b(?:applicant|customer|card ?holder)\W?s? name\b", re.I)
_OTHER_ROLE = re.compile(
    r"father|guarantor|co-?\W?(?:applicant|borrower)", re.IGNORECASE
)
_GUARANTOR = re.compile(r"\bguarantor\b", re.IGNORECASE)
_NAMED = 0.8
_RELATION = re.compile(
    r"(?<=\w{3})\W+(?:[swd]\s*/\s*[o0]\b|(?:son|wife|daughter) of\b).*$",
    re.IGNORECASE | re.DOTALL,
)
_REPORTS = frozenset({"verification_report", "bank_statement", "id_card"})


def same_person(left: str, right: str) -> bool:
    """One longer word of both names is alike; initials and titles say nothing.

    A name written as one word on one page and as two on another is one name.
    """
    left, right = _RELATION.sub("", left), _RELATION.sub("", right)
    whole = [re.sub(r"[^a-z]", "", name.casefold()) for name in (left, right)]
    if min(map(len, whole)) >= _WHOLE_NAME and (
        whole[0] in whole[1] or whole[1] in whole[0]
    ):
        return True
    return any(
        SequenceMatcher(None, a.casefold(), b.casefold()).ratio() >= _LIKE
        for a in _LETTERS.findall(left)
        for b in _LETTERS.findall(right)
    )


def customer_names(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[str]:
    """The spellings of the name that most pages show, or nothing when unclear."""
    if not template.same_person_names:
        return []
    names = [
        item
        for item in observations
        if item.column_key == template.same_person_names[0]
        and item.page_type != "id_card"
        and _LETTERS.search(item.text)
    ]
    best: list[FieldObservation] = []
    for item in names:
        group = [other for other in names if same_person(item.text, other.text)]
        if len({i.page_index for i in group}) > len({i.page_index for i in best}):
            best = group
    if len({item.page_index for item in best}) < _WITNESSES:
        return []
    return [item.text for item in best]


def _owners(texts: Sequence[TranscribedText], names: set[str]) -> list[tuple[int, str]]:
    """The names on a page in reading order, without fathers and husbands."""
    return [
        (number, text.value)
        for number, text in enumerate(texts)
        if text.asked_field in names
        and _LETTERS.search(text.value)
        and not _RELATIVE_LABEL.search(f"{text.section} {text.label}")
        and not _RELATIVE_VALUE.match(text.value)
    ]


def only_the_customers(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str = "",
) -> list[FieldObservation]:
    """Without the values that the page itself gives to somebody else."""
    kept = [i for i in observations if not _of_a_firm(i, pages, template)]
    kept = [i for i in kept if not _is_loan_number(i, file_stem, template)]
    customer = customer_names(kept, template)
    if not customer:
        return kept
    kept = _without_strangers_cards(pages, kept, template, customer)
    kept = _without_strangers_papers(pages, kept, template, customer)
    kept = _without_relatives_papers(pages, kept, template, customer)
    kept = _birth_of_the_customer(pages, kept, template, customer)
    return _without_relatives_name(pages, kept, template, customer)


def _of_a_firm(item: FieldObservation, pages: Pages, template: TemplateConfig) -> bool:
    """A phone or e-mail of a neighbour asked, a shop, a letterhead or the bank."""
    spec = template.field(item.column_key)
    section = (item.section_id or "").replace("_", " ")
    if spec is None:
        return False
    if "pan" in spec.validators and item.page_type == "invoice":
        return True  # the tax number of the firm that wrote it
    parts = template.address_parts
    if parts and spec.key in (*parts.lines, parts.city, parts.state, parts.pin):
        return _REFERENCE.search(section) is not None or (
            _OFFICE.search(f"{section} {item.pdf_label or ''}") is not None
        )
    if not _CONTACT_CHECKS & set(spec.validators):
        return False
    texts = next((t for index, t in pages if index == item.page_index), ())
    if item.page_type == "invoice" or _REFERENCE.search(section):
        return True
    if item.page_type != "application_form" and any(
        _REFERENCE.search(text.section) for text in texts
    ):
        return True  # the form on which others tell what they know of the customer
    if "indian_mobile" in spec.validators:
        return False
    if any(_BANK_CODE.search(text.label) for text in texts):
        return True
    own = compact_text(item.text)
    sections = {t.section for t in texts if compact_text(t.value) == own}
    return item.page_type != "application_form" and any(
        _WEBSITE.search(t.label) and t.section in sections for t in texts
    )


def _is_loan_number(
    item: FieldObservation, file_stem: str, template: TemplateConfig
) -> bool:
    """The number the file is named after, one digit read wrongly."""
    spec = template.field(item.column_key)
    if spec is None or "indian_mobile" not in spec.validators:
        return False
    digits = re.sub(r"\D", "", item.text)
    return any(
        len(number) >= _PART_OF_NUMBER and edit_distance(number[-size:], digits) <= 1
        for number in re.findall(r"\d+", file_stem)
        for size in (len(number), len(digits) - 1, len(digits))
    )


def _without_strangers_cards(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    customer: Sequence[str],
) -> list[FieldObservation]:
    """A card that names only other people; a family's card counts for all of it."""
    names = set(template.same_person_names)
    strangers: set[int] = set()
    cards = {i.page_index for i in observations if i.page_type == "id_card"}
    for index, texts in pages:
        found = [name for _, name in _owners(texts, names)]
        if (
            index in cards
            and found
            and not any(same_person(n, c) for n in found for c in customer)
            and not any(
                _FAMILY_CARD.search(f"{t.section} {t.label} {t.value}") for t in texts
            )
        ):
            strangers.add(index)
    return [i for i in observations if i.page_index not in strangers]


def _without_strangers_papers(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    customer: Sequence[str],
) -> list[FieldObservation]:
    """A report or a bill made out to somebody else, filed here by mistake.

    Another page that shows the same long account number belongs to that person too.
    """
    names = set(template.same_person_names)
    kinds = {i.page_index: i.page_type for i in observations}
    strangers: set[int] = set()
    numbers: dict[int, set[str]] = {}
    own: set[int] = set()
    for index, texts in pages:
        numbers[index] = {
            number
            for text in texts
            for number in _LONG_NUMBER.findall(re.sub(r"[ \-]", "", text.value))
        }
        if any(same_person(t.value, name) for t in texts for name in customer):
            own.add(index)
            continue
        applicants = [
            text.value
            for text in texts
            if text.asked_field in names
            and _APPLICANT.search(f"{text.section} {text.label}")
            and len(_LETTERS.findall(text.value)) >= _WITNESSES
            and (text.model_confidence or 0.0) >= _SURE
        ]
        if applicants and kinds.get(index) in _REPORTS:
            strangers.add(index)
            named = {
                i
                for i, others in pages
                if i not in strangers
                and any(same_person(t.value, a) for t in others for a in applicants)
            }
            strangers |= {
                i for i in named if kinds.get(i, "other") in {*_REPORTS, "other"}
            }
    strangers -= own
    shared = {number for index in strangers for number in numbers.get(index, ())}
    strangers |= {i for i, found in numbers.items() if i not in own and found & shared}
    return [i for i in observations if i.page_index not in strangers]


def _without_relatives_papers(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    customer: Sequence[str],
) -> list[FieldObservation]:
    """Papers of the guarantor or the father, whom the file names as such.

    Such a page names that person, or only a guarantor, and nowhere the customer.
    A long number that stands on it is not the customer's on any other page either.
    """
    names = set(template.same_person_names)
    others = [
        text.value
        for _, texts in pages
        for text in texts
        if text.asked_field in names
        and _OTHER_ROLE.search(f"{text.section} {text.label}")
        and (text.model_confidence or 0.0) >= _NAMED
        and not any(same_person(text.value, name) for name in customer)
    ]
    kinds = {i.page_index: i.page_type for i in observations}
    theirs: set[int] = set()
    guaranteed: set[int] = set()
    numbers: dict[int, set[str]] = {}
    for index, texts in pages:
        numbers[index] = {
            number
            for text in texts
            for number in _LONG_NUMBER.findall(re.sub(r"[ \-]", "", text.value))
        }
        words = [f"{t.section} {t.label} {t.value}" for t in texts]
        if any(
            _FAMILY_CARD.search(word) or any(same_person(word, c) for c in customer)
            for word in words
        ):
            continue
        named = kinds.get(index) in {*_REPORTS, "application_form"} and any(
            same_person(t.label, other)
            or (t.asked_field in names and same_person(t.value, other))
            for t in texts
            if not _RELATIVE_LABEL.search(f"{t.section} {t.label}")
            for other in others
        )
        if named or any(_GUARANTOR.search(f"{t.section} {t.label}") for t in texts):
            (theirs if named else guaranteed).add(index)
    parts = template.address_parts
    places = {*parts.lines, parts.city, parts.state, parts.pin} if parts else set()
    shared = {number for index in theirs for number in numbers[index]}
    return [
        i
        for i in observations
        if i.page_index not in theirs
        and (i.page_index not in guaranteed or i.column_key in places)
        and re.sub(r"\D", "", i.text) not in shared
    ]


def _birth_of_the_customer(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    customer: Sequence[str],
) -> list[FieldObservation]:
    """A date of birth belongs to the name above it, when one is the customer's."""
    births = {f.key for f in template.fields if f.youngest}
    names = set(template.same_person_names)
    by_page = dict(pages)

    def owner(item: FieldObservation) -> str | None:
        texts = by_page.get(item.page_index, ())
        own = compact_text(item.text)
        at = next(
            (
                number
                for number, text in enumerate(texts)
                if compact_text(text.value) == own and text.asked_field in births
            ),
            None,
        )
        if at is None:
            return None
        before = [name for number, name in _owners(texts, names) if number < at]
        return before[-1] if before else None

    owners = {
        id(i): name
        for i in observations
        if i.column_key in births and (name := owner(i)) is not None
    }
    own = {
        key
        for key, name in owners.items()
        if any(same_person(name, c) for c in customer)
    }
    sure = any(
        id(i) in own
        and i.doubt is None
        and (i.model_confidence or 0.0) >= _SURE
        and all(check.passed for check in i.validator_results)
        for i in observations
    )
    if not sure:
        return list(observations)
    return [
        # The customer among the family of a ration card is no other person.
        i.model_copy(update={"section_id": None}) if id(i) in own else i
        for i in observations
        if id(i) not in owners or id(i) in own
    ]


def _without_relatives_name(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    customer: Sequence[str],
) -> list[FieldObservation]:
    """A name the file gives as "W/o ...", unlike the customer's, is a relative's."""
    relatives = [
        match.group(1)
        for _, texts in pages
        for text in texts
        if (match := _RELATIVE_VALUE.match(text.value)) is not None
    ]
    names = set(template.same_person_names)

    def is_relative(item: FieldObservation) -> bool:
        return (
            item.column_key in names
            and any(same_person(item.text, name) for name in relatives)
            and not any(same_person(item.text, name) for name in customer)
        )

    if all(is_relative(i) for i in observations if i.column_key in names):
        return list(observations)
    return [item for item in observations if not is_relative(item)]
