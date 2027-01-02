"""Values that cannot be an answer to their column (only with --ask-fields).

Each rule looks at the shape of a value and the words printed beside it, never at a
file, a bank or a page number. Nothing is worked out: a misfit is left out, and a
date stays the date that was read.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from difflib import SequenceMatcher

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import TranscribedText, ValidationContext
from torus.core.protocols import Row
from torus.core.types import FieldType
from torus.mapping.answers import edit_distance
from torus.mapping.llm_mapper import is_secondary
from torus.mapping.rows import MAIN_ADDRESS_GROUP, FieldObservation, PlannedRow
from torus.readers.general_vlm.transcription import compact_text, section_key
from torus.validate.format import date_parts, parse_date
from torus.validate.lookup import big_cities, known_states, normalise_place
from torus.validate.registry import run_validators

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

# "W/o" is often misread as "N/o" or "H/o". "C/o" is part of an address.
_RELATIVE = re.compile(r"^\W*[swdhn]\s*/\s*o\b", re.IGNORECASE)
_AMOUNT = re.compile(
    r"\b(?:total|amounts?|rs|rupees|value|balance|limit|income|salary)\b", re.IGNORECASE
)
_BIRTH = re.compile(r"birth|\bd\W?o\W?b\b", re.IGNORECASE)
# What a model writes where it sees no label: most often an unreadable page.
_NO_LABEL = ("unknown", "unknown unknown")
_OTHER_DATE = re.compile(
    r"\b(?:date|since|valid|expiry|issued|as on|period|insurance)\b", re.IGNORECASE
)
_PREMIUM = re.compile(r"\b(?:premium|insurance)\b", re.IGNORECASE)
_STOCK = re.compile(r"\b(?:stock|assets|securit(?:y|ies))\b", re.IGNORECASE)
_FEE = re.compile(r"\b(?:fees?|emi|charges?)\b", re.IGNORECASE)
_SAMPLE = re.compile(r"123456780000|^\d{4}123456$")
_SUM = re.compile(r"\d{4,5}-\d{2}")  # "54321-50": rupees and paise
_NO_FACILITY = re.compile(
    r"\b(?:nature of account|promo(?:tion)?|scheme|particulars of transaction)\b",
    re.IGNORECASE,
)
_HELPLINE = re.compile(
    r"\b(?:limited|ltd|care|helpline|if you call)\b", re.IGNORECASE
)  # the phone company's own number on its bill
_LANDLINE = re.compile(r"0\d{2,4}\s*-\s*\d{6,8}")
_PRINTED_LABEL = re.compile(r"[^\d:]{2,30}:")  # "D. No.:" without its answer
_MOBILE = re.compile(r"[6-9]\d{9}")
_CERTIFICATE = re.compile(r"\bcertificate\b", re.IGNORECASE)
_PART_OF_NUMBER = 8
_CARD_NUMBERS = frozenset({"pan", "epic", "driving_licence", "passport"})
_BANK_BRANCH = re.compile(r"^(?:.*\bbank details\b.*|.*\bbranch)\W*$", re.IGNORECASE)
_MONEY = re.compile(
    r"rs\b\W*[\d.,]+.*|[\d.,]+\s*(?:/-|(?:lakhs?|lacs?|crores?|acres?)\b)",
    re.IGNORECASE,
)
_LOAN = re.compile(r"\bloan\b", re.IGNORECASE)
_CHOICES = 2
_BANK = re.compile(r"\bbank\b", re.IGNORECASE)
_SPLIT_NUMBER = re.compile(r"[1-9]\d+\s*-\s*\d+")  # "82-25": a date or a count
_NUMBER_WORD = re.compile(r"\b(?:no|number)\b", re.IGNORECASE)
_PHONE_WORD = re.compile(r"phone|mobile|contact|\btel\b|\bcell|\bph\b", re.IGNORECASE)
_NUMBERS = frozenset(
    {FieldType.PHONE_IN, FieldType.DATE, FieldType.PIN, FieldType.ACCOUNT}
)
_ITEM_NUMBER = re.compile(r"\W*(?:\d{1,2}|[ivx]{1,4}|[a-z])\W*", re.IGNORECASE)
_LISTED = 3
_SAME_NAME = 0.8
_OTHER_NAME = 0.6
_WITNESSES = 2
_SAME_HOME = 0.6
_SURE = 0.95
_CLEAR = 0.8
_LOWEST_RATE = 4
_HIGHEST_RATE = 30
_LOAN_PAPERS = frozenset({"sanction_letter", "promissory_note", "loan_agreement"})
_PARENTS = re.compile(
    r"\b(?:father|mother|guardian|parent)\w*\b.*\b(?:incom|financ|occupat|joining)"
    r"|\binformation on the parent",
    re.IGNORECASE,
)
_NAMED_BANK = re.compile(
    r"\b(?!the\b|savings\b|our\b|main\b|your\b)[a-z]+ bank\b"
    r"(?! (?:details|pass|a/?c|account))"
    r"|\bbank of [a-z]+",
    re.IGNORECASE,
)
_HOME_WORD = re.compile(r"residen|address|\bhome\b", re.IGNORECASE)
_HALF = 0.5
_WHOLE_DOOR = re.compile(r"\d+(?:\s*[-/]\s*\d+)*")
_DOOR = re.compile(r"\d+(?:\s*[-/]\s*\d+)+|\d{3,}")


def _alike(left: str, right: str) -> float:
    return SequenceMatcher(None, compact_text(left), compact_text(right)).ratio()


def _heading(item: FieldObservation) -> str:
    return f"{item.section_id or ''} {item.pdf_label or ''}".replace("_", " ")


def without_misfits(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str = "",
) -> list[FieldObservation]:
    """Before anything is chosen, so that a right value can take the place."""
    observations = _of_the_insured(observations, template)
    printed = _printed_words(pages, template)
    loose = {f.key for f in template.fields if "short_text" in f.validators}
    lists = _printed_lists(pages, template)
    to_bank = {
        (index, section_key(text.section))
        for index, texts in pages
        for text in texts
        if compact_text(text.section) == "to"
        and _BANK.search(f"{text.label} {text.value}")
    }
    parts = template.address_parts
    places = {*parts.lines, parts.city, parts.state, parts.pin} if parts else set()
    lines = set(parts.lines) if parts else set()
    towns = {parts.city, parts.state} if parts else set()
    town_keys = {parts.city, parts.pin} if parts else set()
    own_facts = {
        f.key
        for f in template.fields
        if f.prefer_fuller
        or f.youngest
        or f.type is FieldType.ACCOUNT
        or _CARD_NUMBERS & set(f.validators)
    }
    names = [i.text for i in observations if i.column_key in template.same_person_names]

    def misfit(item: FieldObservation) -> bool:
        spec = template.field(item.column_key)
        if spec is None:
            return False
        key, heading, own = spec.key, _heading(item), compact_text(item.text)
        if (
            key in loose | lines
            and item.page_type != "id_card"
            and (item.page_index, own) in printed
        ):
            return True
        if _PRINTED_LABEL.fullmatch(item.text.strip()):
            return True
        if spec.type is FieldType.ACCOUNT and _in_file_name(item.text, file_stem):
            return True
        if _CARD_NUMBERS & set(spec.validators) and not any(
            ch.isdigit() for ch in item.text
        ):
            return True
        if "driving_licence" in spec.validators and _MOBILE.fullmatch(own):
            return True
        if "epic" in spec.validators and _CERTIFICATE.search(heading):
            return True
        if (item.page_index, key, own) in lists:
            return True
        if _SAMPLE.search(re.sub(r"\D", "", item.text)) and spec.type in _NUMBERS:
            return True  # a card or a phone number printed as an example
        if (
            "short_text" in spec.validators
            and not spec.prefer_fuller
            and _NO_FACILITY.search(heading)
        ):
            return True
        if spec.key == "constitution" and "/" in item.text:
            return True  # two printed choices, not an answer
        if "indian_landline" in spec.validators and _SUM.fullmatch(item.text.strip()):
            return True
        if "interest_rate" in spec.validators and (
            _PREMIUM.search(heading) or _FEE.search(heading) or not _is_a_rate(item)
        ):
            return True
        if key in own_facts and _PARENTS.search(heading):
            return True
        if (
            key in town_keys
            and _NAMED_BANK.search(heading)
            and not _HOME_WORD.search(heading)
        ):
            return True
        if key in lines and re.fullmatch(r"\W*[mn]il+\W*", item.text, re.IGNORECASE):
            return True  # "nil"
        if spec.prefer_fuller and _STOCK.search(heading):
            return True
        if key in places and _RELATIVE.match(item.text):
            return True
        if key in lines and _MONEY.match(item.text.strip()):
            return True
        if (
            spec.prefer_fuller
            # Printed choices, or the kind of loan, are not what someone does.
            and (item.text.count("/") >= _CHOICES or _LOAN.search(heading))
            and not _beside(heading, spec)
        ):
            return True
        if key in lines and (
            (item.page_index, item.section_id) in to_bank
            or _BANK_BRANCH.search(heading)
            or item.page_type != "id_card"
            and _bare_number(item.text, item.pdf_label)
        ):
            return True
        if key in towns and not _is_known_place(item.text):
            return any(_alike(item.text, name) >= _SAME_NAME for name in names)
        if spec.type is FieldType.PIN:
            unlabelled = heading.strip().lower() in _NO_LABEL
            return unlabelled or _AMOUNT.search(heading) is not None
        if spec.youngest:
            if item.page_type != "id_card" and date_parts(item.pdf_label or ""):
                return True  # one date given as the label of another
            return bool(_OTHER_DATE.search(heading)) and not _BIRTH.search(heading)
        if "std_code" in spec.validators:
            return (
                _SPLIT_NUMBER.fullmatch(item.text.strip()) is not None
                or compact_text(item.pdf_label or "") == own
            )
        if "indian_mobile" in spec.validators:
            if _LANDLINE.fullmatch(item.text.strip()):
                return True
            if item.page_type != "application_form" and _HELPLINE.search(heading):
                return True
            # Without a label of its own; the heading names another number.
            return (
                (item.pdf_label or "(").startswith("(")
                and bool(_NUMBER_WORD.search(heading.replace("(no label)", "")))
                and not _PHONE_WORD.search(heading)
            )
        return False

    kept = [item for item in observations if not misfit(item)]
    kept = [_tidied(item, template) for item in kept]
    kept = _labelled_first(_unfound_last(pages, kept, template), template)
    kept = _clearer_twin(kept, template)
    kept = _door_on_most_pages(pages, kept, template)
    return _doubt_lone_names(kept, template)


def _of_the_insured(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """State and PIN code typed under "Insured" on the loan's insurance policy.

    The policy is a printed brochure, which answers nothing else. They fill a gap
    only: with any other answer for the column nothing changes.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    gaps = {parts.state, parts.pin} - {
        i.column_key
        for i in observations
        if not i.doubtful_page
        and not i.off_route
        and (i.model_confidence or 0.0) >= _HALF
        and all(check.passed for check in i.validator_results)
    }
    return [
        i.model_copy(
            update={"doubtful_page": False, "off_route": False, "section_id": None}
        )
        if i.column_key in gaps
        and i.doubtful_page
        and (i.section_id or "") == "insured"
        and (i.model_confidence or 0.0) >= _SURE
        else i
        for i in observations
    ]


def _door_on_most_pages(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A guarantor's house number stands on few pages, the customer's on many.

    Only when one number is on at least three pages and on twice as many as the
    other. "4743" and "47-43" are the same number.
    """
    parts = template.address_parts
    spec = template.field(parts.lines[0]) if parts else None
    if parts is None or spec is None:
        return list(observations)
    seen: dict[str, set[int]] = defaultdict(set)
    for index, texts in pages:
        for text in texts:
            if text.asked_field in parts.lines:
                for door in _DOOR.findall(text.value):
                    seen[re.sub(r"\D", "", door)].add(index)
    homes = {
        id(item): door
        for item in observations
        if item.column_key == spec.key
        and not item.doubtful_page
        and not item.off_route
        and item.page_type != "id_card"
        and not is_secondary(item, template, spec)
        and (door := _door(item.text))
    }
    if not homes:
        return list(observations)
    best = max(homes.values(), key=lambda door: len(seen[door]))
    most = len(seen[best])
    note = "ANOTHER HOUSE NUMBER IS ON MORE PAGES"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if most >= _LISTED
        and id(item) in homes
        and 2 * len(seen[homes[id(item)]]) <= most
        or most >= _LISTED
        and item.column_key == spec.key
        and not is_secondary(item, template, spec)
        and edit_distance(compact_text(item.text), best) == 1
        and not compact_text(item.text).isdigit()
        and best not in compact_text(item.text)
        else item
        for item in observations
    ]


def _door(text: str) -> str | None:
    found = _DOOR.search(text)
    return re.sub(r"\D", "", found[0]) if found else None


def _clearer_twin(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Of two short answers one character apart, the one that was read more surely."""
    loose = {
        f.key
        for f in template.fields
        if "short_text" in f.validators and f.cardinality == "per_pack"
    }

    def beaten(item: FieldObservation) -> bool:
        own = compact_text(item.text)
        return (
            item.column_key in loose
            and item.second_look == "unclear"
            and any(
                other.column_key == item.column_key
                and not other.doubtful_page
                and other.second_look != "unclear"
                and (other.model_confidence or 0.0) > (item.model_confidence or 0.0)
                and edit_distance(compact_text(other.text), own) == 1
                for other in observations
            )
        )

    note = "ANOTHER PAGE SHOWS IT MORE CLEARLY"
    return [
        i.model_copy(update={"doubt": i.doubt or note}) if beaten(i) else i
        for i in observations
    ]


def _is_a_rate(item: FieldObservation) -> bool:
    """Without a label only a sure "12.25" on a loan paper is taken for the rate."""
    label = item.pdf_label or "("
    if not label.startswith("(") and any(ch.isalpha() for ch in label):
        return True
    rate = re.fullmatch(r"\s*(\d{1,2}\.\d{1,2})\s*%?\s*", item.text)
    heading = (item.section_id or "unknown").replace("_", " ")
    return bool(re.search(r"\b(?:roi|rate|interest)\b", heading)) or (
        rate is not None
        and _LOWEST_RATE <= float(rate[1]) <= _HIGHEST_RATE
        and item.page_type in _LOAN_PAPERS
        and (item.model_confidence or 0.0) >= _SURE
    )


def _tidied(item: FieldObservation, template: TemplateConfig) -> FieldObservation:
    """ "11.75% Monthly" is the rate and how often it is paid."""
    spec = template.field(item.column_key)
    text = item.text
    if spec is not None and "interest_rate" in spec.validators:
        rate = re.match(r"\s*(\d[\d. ]*%)\s*[A-Za-z]+\s*$", text)
        text = rate.group(1) if rate else text
    if spec is not None and "indian_landline" in spec.validators:
        text = re.sub(r"^(\D*\d{6,8})\s*/\s*\d{1,3}\s*$", r"\1", text)  # "/ 13"
    if item.column_key in template.same_person_names:
        text = re.sub(
            r"\s*\((?:co-?)?(?:borrower|applicant)\)\s*$", "", text, flags=re.I
        )
        text = text.lstrip(" -:")
    if spec is not None and "short_text" in spec.validators:
        text = re.sub(r"\s+[-:]+\s*$", "", text)
    return item if text == item.text else item.model_copy(update={"text": text})


def _unfound_last(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """What the second look could not find counts only when nothing sure is there."""
    unfound = {
        (index, compact_text(text.value))
        for index, texts in pages
        for text in texts
        if text.second_look == "not_found"
    }

    def lost(item: FieldObservation) -> bool:
        return (item.page_index, compact_text(item.text)) in unfound

    parts = template.address_parts
    places = {*parts.lines, parts.city, parts.state, parts.pin} if parts else set()
    better = {
        item.column_key
        for item in observations
        if not lost(item)
        and item.column_key not in places  # a part follows its own address
        and not item.doubtful_page
        and not item.off_route
        and item.doubt is None
        and (item.model_confidence or 0.0) >= _SURE
        and (spec := template.field(item.column_key)) is not None
        and _beside(item.pdf_label or "", spec)
        and all(check.passed for check in item.validator_results)
    }
    note = "NOT FOUND AGAIN, ANOTHER PAGE IS CLEARER"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if item.column_key in better and lost(item)
        else item
        for item in observations
    ]


def _bare_number(text: str, label: str | None) -> bool:
    """ "23-28" given as its own label: a number somewhere on a page, no address."""
    return compact_text(text) == compact_text(label or "") and not any(
        ch.isalpha() for ch in text
    )


def _beside(heading: str, spec: FieldSpec) -> bool:
    """The heading holds the printed question of this column."""
    own = compact_text(heading)
    return any(compact_text(label) in own for label in spec.synonyms)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{3,}", text.casefold()))


def _is_known_place(text: str) -> bool:
    return (
        normalise_place(text) in big_cities()
        or known_states().canonical(text) is not None
    )


def without_printed(pages: Pages, template: TemplateConfig) -> Pages:
    """The readings without the rows of printed tables, for whole addresses."""
    printed = _printed_words(pages, template)
    return [
        (
            index,
            [
                t
                for t in texts
                if (index, compact_text(t.value)) not in printed
                and not _MONEY.match(t.value.strip())
            ],
        )
        for index, texts in pages
    ]


def _labelled_first(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """What someone does: a sure answer beside its printed question counts first."""
    asked = {
        f.key: [compact_text(label) for label in f.synonyms]
        for f in template.fields
        if f.prefer_fuller
        or (
            "short_text" in f.validators
            and f.cardinality == "per_pack"
            and f.derived is None
        )
    }

    def beside_question(item: FieldObservation) -> bool:
        heading = compact_text(_heading(item))
        return any(label in heading for label in asked[item.column_key])

    def unsure(item: FieldObservation) -> bool:
        return item.column_key not in fuller and (item.model_confidence or 0.0) < _CLEAR

    fuller = {f.key for f in template.fields if f.prefer_fuller}
    settled: dict[str, set[str]] = defaultdict(set)
    for item in observations:
        if (
            item.column_key in asked
            and beside_question(item)
            and (item.model_confidence or 0.0) >= _SURE
        ):
            settled[item.column_key] |= _words(item.text)
    note = "NOT BESIDE ITS QUESTION"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if item.column_key in settled
        and (unsure(item) or not beside_question(item))
        and not _words(item.text) & settled[item.column_key]
        else item
        for item in observations
    ]


def _in_file_name(text: str, file_stem: str) -> bool:
    """The number the file is named after, or the end of it, is the loan's own."""
    digits = re.sub(r"\D", "", text)
    numbers = re.findall(r"\d+", file_stem)
    return len(digits) >= _PART_OF_NUMBER and any(n.endswith(digits) for n in numbers)


def _printed_words(pages: Pages, template: TemplateConfig) -> set[tuple[int, str]]:
    """Printed words of a form: no digit in them, yet offered as a number too.

    The same goes for the rows of a printed table, each given as its own label.
    """
    numbers = {f.key for f in template.fields if f.type in _NUMBERS}
    found: set[tuple[int, str]] = set()
    for index, texts in pages:
        itself: set[str] = set()
        for text in texts:
            value = compact_text(text.value)
            if not value or any(ch.isdigit() for ch in value):
                continue
            if text.asked_field in numbers:
                found.add((index, value))
            if value == compact_text(text.label):
                itself.add(value)
        if len(itself) > 1:
            found |= {(index, value) for value in itself}
    return found


def _printed_lists(pages: Pages, template: TemplateConfig) -> set[tuple[int, str, str]]:
    """Numbered lines of one printed list, all offered for the same column.

    Three first lines under one label are the addresses of a list of people.
    """
    lines = set(template.address_parts.lines) if template.address_parts else set()
    loose = {f.key for f in template.fields if "short_text" in f.validators}
    found: set[tuple[int, str, str]] = set()
    for index, texts in pages:
        rows: dict[str, set[str]] = defaultdict(set)
        for text in texts:
            if text.asked_field in loose and _ITEM_NUMBER.fullmatch(text.label):
                rows[text.asked_field or ""].add(compact_text(text.value))
        for text in texts:
            if text.asked_field in loose:
                place = f"{text.asked_field}|{text.section}|{text.label}"
                rows[place].add(compact_text(text.value))
        for text in texts:
            if text.asked_field in lines and (text.label or text.section):
                place = f"{text.asked_field}|{text.section}|{text.label}"
                value = compact_text(text.value)
                if all(_alike(value, other) < _SAME_HOME for other in rows[place]):
                    rows[place].add(value)
        for place, values in rows.items():
            key = place.split("|")[0]
            if len(values) >= _LISTED:
                found |= {(index, key, value) for value in values}
    return found


def _under_own_label(item: FieldObservation, template: TemplateConfig) -> bool:
    spec = template.field(item.column_key)
    known = {compact_text(label) for label in spec.synonyms} if spec else set()
    return compact_text(item.pdf_label or "") in known


def _doubt_lone_names(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A name only one page shows, or read unsurely, when other pages know better.

    It stays as evidence, for it still says whose card a page is.
    """
    names = [
        item
        for item in observations
        if item.column_key in template.same_person_names
        and not item.doubtful_page
        and item.page_type != "id_card"
        and (spec := template.field(item.column_key)) is not None
        and not is_secondary(item, template, spec)
    ]

    def pages_like(item: FieldObservation, limit: float) -> set[int]:
        return {
            other.page_index
            for other in names
            if other.page_index != item.page_index
            and _alike(item.text, other.text) >= limit
        }

    agreed = [i for i in names if len(pages_like(i, _SAME_NAME)) >= _WITNESSES]
    sure = [i for i in agreed if (i.model_confidence or 0.0) >= _SURE]

    def doubtful(item: FieldObservation) -> bool:
        likeness = [_alike(item.text, other.text) for other in agreed]
        if not likeness:
            return False
        if max(likeness) < _OTHER_NAME:
            return not pages_like(item, _SAME_NAME)
        return False

    lone = {id(item) for item in names if doubtful(item)}
    if (
        sure
        and any(id(i) in lone and _under_own_label(i, template) for i in names)
        and not any(_under_own_label(i, template) for i in agreed)
    ):
        # Its label misled, so the surest of the agreeing readings counts.
        lone |= {id(i) for i in names if (i.model_confidence or 0.0) < _SURE}
    note = "OTHER PAGES SHOW ANOTHER NAME"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if id(item) in lone
        else item
        for item in observations
    ]


def sanctioned_on(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """The date on top of the sanction paper, when other pages bear it out.

    Its label is only "Date", so alone it proves nothing. Another date of the file
    replaces it when at least two pages show that one and a single digit differs.
    """
    spec = template.field("sanction_date")
    kinds = {k.id: k for k in template.document_kinds}
    if spec is None or any(
        item.column_key == spec.key
        and not item.doubtful_page
        and date_parts(item.text) is not None
        for item in observations
    ):
        return list(observations)
    papers = {
        page_type
        for name in spec.best_documents
        if name in kinds
        for page_type in kinds[name].page_types
    }
    seen: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    for index, texts in pages:
        for text in texts:
            if (day := date_parts(text.value)) is not None:
                seen[day].add(index)
    for item in observations:
        if item.page_type not in papers or item.column_key != _DATED:
            continue
        day = date_parts(item.text)
        if day is None:
            continue
        others = {d for d, at in seen.items() if len(at - {item.page_index}) >= 2}
        near = [d for d in others if _one_digit_apart(d, day)]
        found: str | None = None
        often = len(near) == 1 and len(seen[near[0]]) >= 2 * len(seen[day])
        if len(seen[day]) >= _WITNESSES and not often:
            found = item.text
        elif len(near) == 1:
            found = next(
                t.value
                for _, texts in pages
                for t in texts
                if date_parts(t.value) == near[0]
            )
        if found is not None:
            context = ValidationContext(column_key=spec.key, document_id="same-file")
            checks = run_validators(spec.validators, found, context)
            update = {
                "column_key": spec.key,
                "text": found,
                "validator_results": checks,
            }
            return [*observations, item.model_copy(update=update)]
    return list(observations)


_DATED = "_page_date"


def page_dates(pages: Pages, kinds: dict[int, str | None]) -> list[FieldObservation]:
    """Every date labelled only "Date", kept apart from all columns."""
    return [
        FieldObservation(
            column_key=_DATED,
            region_id=f"date:{index}:{number}",
            page_index=index,
            bbox=text.value_box or text.piece,
            pdf_label=text.label,
            text=text.value,
            confidence=0.0,
            anchored=True,
            page_type=kinds.get(index),
            in_place=True,
            model_confidence=text.model_confidence,
        )
        for index, texts in pages
        for number, text in enumerate(texts)
        if compact_text(text.label or text.section) in ("date", "dated", "dt")
        and date_parts(text.value) is not None
    ]


def _one_digit_apart(one: tuple[int, int, int], other: tuple[int, int, int]) -> bool:
    left, right = ("".join(f"{part:02d}" for part in day) for day in (one, other))
    return sum(a != b for a, b in zip(left, right, strict=True)) == 1


def one_date_format(rows: Sequence[Row], template: TemplateConfig) -> list[Row]:
    """10101980 and 10.10.1980 as 10/10/1980. A short year stays short."""
    dates = {f.key for f in template.fields if f.type is FieldType.DATE}
    result: list[Row] = []
    for row in rows:
        new = dict(row)
        for key in dates & row.keys():
            day = parse_date(str(row[key].value or ""))
            short = date_parts(str(row[key].value or ""))
            if isinstance(day, date) or short is not None:
                text = (
                    f"{day:%d/%m/%Y}"
                    if isinstance(day, date)
                    else "/".join(f"{part:02d}" for part in short or ())
                )
                new[key] = row[key].model_copy(update={"value": text})
        result.append(new)
    return result


def without_repeated_rows(
    rows: Sequence[Row], planned: Sequence[PlannedRow], template: TemplateConfig
) -> tuple[list[Row], list[PlannedRow]]:
    """Extra rows that hold no address, or the home address read a second time."""
    parts = template.address_parts
    if parts is None:
        return list(rows), list(planned)
    keys = [*parts.lines, parts.city, parts.state, parts.pin]
    beside = [k for k in (parts.std_code, parts.landline) if k]

    def texts(row: Row, wanted: Sequence[str]) -> dict[str, str]:
        return {k: str(row[k].value) for k in wanted if k and k in row and row[k].value}

    kept: list[tuple[Row, PlannedRow]] = []
    for row, plan in zip(rows, planned, strict=True):
        first = next((r for r, p in kept if p.person_index == plan.person_index), None)
        if first is None or plan.address_group in (None, MAIN_ADDRESS_GROUP):
            kept.append((row, plan))
            continue
        own, home = texts(row, keys), texts(first, keys)
        own_phone = texts(row, beside)
        if not own and not own_phone:
            continue
        if own_phone and own_phone != texts(first, beside):
            kept.append((row, plan))
            continue
        if not _same_home(own, home, parts.lines, parts.pin):
            kept.append((row, plan))
    return [row for row, _ in kept], [plan for _, plan in kept]


def _same_home(
    own: dict[str, str], home: dict[str, str], lines: Sequence[str], pin: str
) -> bool:
    if own and pin not in own:
        return _repeats(own, home, lines)
    if not own or pin not in home:
        return False
    if edit_distance(own[pin], home[pin]) > 1:
        return False
    here = [own[k] for k in lines if k in own]
    there = " ".join(home[k] for k in lines if k in home)
    if len(here) == 1 and own[pin] == home[pin]:
        # One line without a number, in the same PIN area: the end of the address.
        return not any(ch.isdigit() for ch in here[0])
    if sorted(_digits(" ".join(here))) != sorted(_digits(there)):
        return False  # another door number; "J-09" and "J-90" are one misread
    return len(here) > 1 and _alike(" ".join(here), there) >= _SAME_HOME


def _repeats(own: dict[str, str], home: dict[str, str], lines: Sequence[str]) -> bool:
    """Without a PIN code: the same whole house number, and no line that is new."""
    mine = [own[key] for key in lines if key in own]
    theirs = [home[key] for key in lines if key in home]
    doors = [_WHOLE_DOOR.search(" ".join(texts)) for texts in (mine, theirs)]
    if doors[0] is None or doors[1] is None:
        return False
    if _numbers(doors[0][0]) != _numbers(doors[1][0]):
        return False
    words = [text for text in mine if re.search(r"[A-Za-z]{3}", text)]
    return bool(words) and all(
        any(
            _alike(compact_text(text), compact_text(piece)) >= _SAME_HOME
            for line in theirs
            for piece in (line, *line.split(","))
        )
        for text in words
    )


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text)


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())
