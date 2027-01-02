"""Values that another paper of the file bears out, and words that are not a value.

Each rule looks only at the label, the kind of page and what the other pages say;
only with --ask-fields.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from torus.config.schemas import TemplateConfig
from torus.core.models import TranscribedText, ValidationContext, ValidationResult
from torus.core.protocols import Row
from torus.core.types import FieldType
from torus.mapping.answers import edit_distance
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.service.belongs import _found, customer_names
from torus.validate.format import date_parts
from torus.validate.lookup import known_states
from torus.validate.registry import run_validators

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]
_Day = tuple[int, int, int]
_Place = tuple[int, TranscribedText]

_SURE = 0.95
_CLEAR = 0.8
_LOAN_PAPERS = frozenset({"promissory_note", "loan_agreement"})
_SANCTIONED = re.compile(
    r"\W*(?:[a-z\d]{1,3}\W+)?(?:date of sanction|sanction(?:ed)?\s*(?:date|on))\W*",
    re.IGNORECASE,
)
_HOLDING = re.compile(
    r"\b(?:either|anyone|former|jointly)\b.*\bsurvivor", re.IGNORECASE
)
_SINCE = re.compile(r"\s*[=,\-]?\s*(?:since\s*)?\(?(?:19|20)\d\d\)?\s*$", re.IGNORECASE)
_ONE_AS_MARK = re.compile(r"\s*([!|l\d]{1,2})[:.](\d{1,2})\s*%?\W*")
_SAVINGS = re.compile(r"\b(?:sb|savings?|current)\b.*\baccount\b", re.IGNORECASE)
_ACCOUNT_PAPERS = frozenset(
    {"application_form", "form_continuation", "promissory_note"}
)
_RELATIVE = re.compile(
    r"\W*(?:address\W+)?(?:[swdc]\W?o\b\W*[^,\d]+,\s*)?(?=\W*\d)", re.IGNORECASE
)
_DOOR = re.compile(r"\W*(?:(?:door|house|h|d|plot)?\W*no\W*)?\d[\w/\- ]{0,10}", re.I)
_STREET = re.compile(r"\b(?:street|st|lane|road|rd|nagar|avenue|salai)\b", re.I)
_PIN_AT_END = re.compile(r"[\s,.\-]*[1-9]\d{2}\s?\d{3}\W*$")
_MANY_PARTS = 4
_MANY_DIGITS = 5


def agreed(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    kinds: Mapping[int, str | None],
) -> list[FieldObservation]:
    """Before the values are chosen, so that a right one can take the place."""
    found = [_cleaned(i, template) for i in observations if not _no_value(i, template)]
    found = _not_the_mobile(found, template)
    found = _facility_not_work(found, template)
    found = _email_read_first(pages, found, template)
    found = _born_with_the_name(pages, found, template)
    found = _state_on_other_boxes(found, template)
    return [*found, *_account_under_heading(pages, kinds, found, template)]


def _no_value(item: FieldObservation, template: TemplateConfig) -> bool:
    """ "Either or Survivor" is no town; a number that is its own label no PIN code."""
    parts = template.address_parts
    spec = template.field(item.column_key)
    if spec is None:
        return False
    if parts and item.column_key in {*parts.lines, parts.city, parts.state}:
        return _HOLDING.search(item.text) is not None
    if "email" in spec.validators:
        host = item.text.rpartition("@")[2]
        return sum(ch.isdigit() for ch in host) >= _MANY_DIGITS
    return False


def _cleaned(item: FieldObservation, template: TemplateConfig) -> FieldObservation:
    """The value without a 1 that was read as a mark."""
    spec = template.field(item.column_key)
    text = item.text
    if spec is None:
        return item
    if "interest_rate" in spec.validators and re.search(r"[!|l:]", text):
        rate = _ONE_AS_MARK.fullmatch(text)
        if rate:
            text = f"{re.sub(r'[!|l]', '1', rate[1])}.{rate[2]}"
    if text == item.text or not text.strip():
        return item
    return item.model_copy(update={"text": text})


def _not_the_mobile(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A ten digit number without a label that is also the mobile is no account."""
    checks = {f.key: f for f in template.fields}

    def digits(item: FieldObservation) -> str:
        return re.sub(r"\D", "", item.text)

    mobiles = (
        {
            digits(i)[-10:]
            for i in observations
            if "indian_mobile" in checks[i.column_key].validators
        }
        if observations
        else set()
    )
    return [
        i
        for i in observations
        if checks[i.column_key].type is not FieldType.ACCOUNT
        or digits(i) not in mobiles
        or re.search(r"[a-z]", i.pdf_label or "", re.IGNORECASE)
    ]


def _facility_not_work(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Tailoring" under "Nature of Facility" is what the customer does."""
    work = {
        compact_text(i.text)
        for i in observations
        if (f := template.field(i.column_key)) is not None and f.prefer_fuller
    }
    return [
        i
        for i in observations
        if i.column_key != "nature_of_facility_docs" or compact_text(i.text) not in work
    ]


def _state_on_other_boxes(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A state read unsurely, which two other boxes of that page surely show."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    sure = [
        i
        for i in observations
        if i.column_key == parts.state and (i.model_confidence or 0.0) >= _SURE
    ]
    result = []
    for item in observations:
        same = [
            i.model_confidence or 0.0
            for i in sure
            if i.page_index == item.page_index
            and i.section_id != item.section_id
            and compact_text(i.text) == compact_text(item.text)
        ]
        if (
            item.column_key == parts.state
            and (item.model_confidence or 0.0) < _CLEAR
            and len(same) > 1
        ):
            item = item.model_copy(update={"model_confidence": min(same)})
        result.append(item)
    return result


def _born_with_the_name(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A birth date beside another person's name, where the customer's has one too."""
    keys = {f.key for f in template.fields if f.youngest}
    own = [compact_text(name) for name in customer_names(observations, template)]
    named: dict[int, list[str]] = {}
    for index, texts in pages:
        for text in texts:
            if (
                text.asked_field in template.same_person_names
                and (text.model_confidence or 0.0) >= _CLEAR
                and sum(ch.isalpha() for ch in text.value) >= _MANY_DIGITS
            ):
                named.setdefault(index, []).append(compact_text(text.value))

    def customers(index: int) -> bool:
        return any(name in there for name in own for there in named.get(index, []))

    def labelled(item: FieldObservation) -> bool:
        return "birth" in (item.pdf_label or "").lower()

    born = [i for i in observations if i.column_key in keys and labelled(i)]
    sure = [
        i
        for i in born
        if customers(i.page_index) and (i.model_confidence or 0.0) >= _SURE
    ]
    if not own or not sure:
        return list(observations)
    note = f"THE CUSTOMER'S DATE IS ON PAGE {sure[0].page_index + 1}"
    wrong = {
        id(i) for i in born if named.get(i.page_index) and not customers(i.page_index)
    }
    return [
        i.model_copy(update={"doubt": note}) if id(i) in wrong else i
        for i in observations
    ]


def _email_read_first(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """The closer look changed an address that another page shows as first read."""
    result = []
    for item in observations:
        spec = template.field(item.column_key)
        if (
            spec is not None
            and "email" in spec.validators
            and item.second_look == "changed"
        ):
            own = item.text.strip().casefold()
            first = {
                t.value.strip().casefold()
                for index, texts in pages
                if index == item.page_index
                for t in texts
                if t.second_look == "doubted"
                and edit_distance(t.value.strip().casefold(), own) in (1, 2)
            }
            other = {
                t.value.strip().casefold()
                for index, texts in pages
                if index != item.page_index
                for t in texts
                if (t.model_confidence or 0.0) >= _CLEAR
            }
            if own not in other and len(first & other) == 1:
                item = item.model_copy(update={"text": (first & other).pop()})
        result.append(item)
    return result


def _checks(key: str, text: str, template: TemplateConfig) -> list[ValidationResult]:
    spec = template.field(key)
    context = ValidationContext(column_key=key, document_id="same-file")
    return run_validators(spec.validators, text, context) if spec else []


def parts_of_home(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "S/O: A, 12/3, North Street, Town, State" read whole as the first line."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    states = known_states()
    result: list[FieldObservation] = []
    for item in observations:
        pieces = [
            p.strip(" .")
            for p in _PIN_AT_END.sub("", _RELATIVE.sub("", item.text, count=1)).split(
                ","
            )
        ]
        if (
            item.column_key != parts.lines[0]
            or len(pieces) < _MANY_PARTS
            or states.canonical(pieces[-1]) is None
            or not _DOOR.fullmatch(pieces[0])
            or not _STREET.search(pieces[1])
        ):
            result.append(item)
            continue
        cells = zip(
            (*parts.lines[:3], parts.state),
            (*pieces[:3], pieces[-1]),
            strict=False,
        )
        for key, text in cells:
            result.append(
                item.model_copy(
                    update={
                        "column_key": key,
                        "text": text,
                        "region_id": f"{item.region_id}:{key}",
                        "validator_results": _checks(key, text, template),
                    }
                )
            )
    return result


def work_without_year(rows: Sequence[Row], template: TemplateConfig) -> list[Row]:
    """ "Textiles = 2002" is the work and the year it began."""
    work = {f.key for f in template.fields if f.prefer_fuller}
    result: list[Row] = []
    for row in rows:
        new = dict(row)
        for key in work & row.keys():
            text = _SINCE.sub("", str(row[key].value or ""))
            if text.strip() and text != row[key].value:
                new[key] = row[key].model_copy(update={"value": text})
        result.append(new)
    return result


def sanctioned_by_papers(
    pages: Pages,
    kinds: Mapping[int, str | None],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """A labelled sanction date counts; then the day shared with the loan papers.

    A later letter of the bank has a date of its own, which no promissory note or
    agreement shows. Two different days settle nothing.
    """
    spec = template.field("sanction_date")
    if spec is None:
        return list(observations)
    labelled: dict[_Day, _Place] = {}
    letters: dict[_Day, _Place] = {}
    papers: set[_Day] = set()
    for index, texts in pages:
        for text in texts:
            day = date_parts(text.value.strip(" .,"))
            if (
                day is None
                or (text.model_confidence or 0.0) < _SURE
                or text.second_look == "not_found"
            ):
                continue
            only_date = compact_text(text.label or text.section) in ("date", "dated")
            if _SANCTIONED.fullmatch(text.label or text.section):
                labelled.setdefault(day, (index, text))
            elif kinds.get(index) in _LOAN_PAPERS:
                papers.add(day)
            elif kinds.get(index) == "sanction_letter" and (
                only_date or text.asked_field == spec.key
            ):
                letters.setdefault(day, (index, text))
    told = {
        date_parts(i.text.strip(" .,"))
        for i in observations
        if i.column_key == spec.key
    }
    if len(labelled) != 1 and told & papers:
        # The day that is there already stands on the loan papers too.
        return [
            i
            for i in observations
            if i.column_key != spec.key or date_parts(i.text.strip(" .,")) in papers
        ]
    shared = {day: place for day, place in letters.items() if day in papers}
    found = labelled if len(labelled) == 1 else shared
    if len(found) != 1:
        return list(observations)
    day, (index, text) = next(iter(found.items()))
    others = [
        i
        for i in observations
        if i.column_key != spec.key or date_parts(i.text.strip(" .,")) == day
    ]
    label = text.label or text.section or "Date"
    return [*others, _found(spec, index, text, label, text.value.strip(" .,"))]


def _account_under_heading(
    pages: Pages,
    kinds: Mapping[int, str | None],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """ "Current/SB account No" read as a heading, with the number below it."""
    spec = next((f for f in template.fields if f.type is FieldType.ACCOUNT), None)
    if spec is None or any(i.column_key == spec.key for i in observations):
        return []
    found = {
        text.value.strip(): (index, text)
        for index, texts in pages
        if kinds.get(index) in _ACCOUNT_PAPERS
        for text in texts
        if not text.label.strip()
        and text.asked_field == spec.key
        and _SAVINGS.search(text.section)
        and re.fullmatch(r"\d{9,18}", text.value.strip())
        and (text.model_confidence or 0.0) >= _SURE
        and text.second_look != "not_found"
    }
    if len(found) != 1:
        return []
    value, (index, text) = next(iter(found.items()))
    return [_found(spec, index, text, text.section, value)]
