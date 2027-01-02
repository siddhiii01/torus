"""Small slips that the rest of the same file settles (only with --ask-fields).

A handwritten box is often misread by one letter while the same thing stands typed
or more clearly somewhere else in the file. Nothing here is worked out or invented:
every value that is written was read in this file, and what stood in its place is
kept in the note for the person who checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from itertools import groupby

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import TranscribedText, ValidationContext
from torus.core.protocols import Row
from torus.core.types import FieldType
from torus.mapping.answers import edit_distance
from torus.mapping.llm_mapper import is_secondary
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.validate.lookup import known_states, normalise_place
from torus.validate.registry import run_validators

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

_SURE = 0.9
_CLEARLY_SURER = 0.05
_LONG = 8  # letters; one odd letter in a shorter word can be another word
_SAME_PLACE = 0.7  # one area name, read from handwriting and from print
_SAME_PERSON = 0.6  # a handwritten name, read twice
_WITNESSES = 2
_PIN = re.compile(r"[1-9]\d{2}\s?\d{3}")
_AREA_CODE = re.compile(r"\(?0\d{2,4}\)?\s*-?")
_IN_BRACKETS = re.compile(r"\s*\([^()]*\)\s*$")
_BORROWER = re.compile(r"(?<!co)(?<!co[- ])\bborrower\b", re.IGNORECASE)
_OTHER_ROLE = re.compile(r"guarant|co-?\s?(?:borrow|appl)|witness", re.IGNORECASE)


def settle_small_slips(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Before the addresses are laid out."""
    observations = _without_misplaced(pages, observations, template)
    observations = _without_town_as_line(observations, template)
    observations = _without_office_on_card(observations, template)
    found = [*observations, *_area_codes(pages, observations, template)]
    found += _written_role(observations, template)
    found = _without_fragments(found, template)
    found = [_place_without_note(item, template) for item in found]
    found = [_number_alone(item, template) for item in found]
    found = _known_state(found, template)
    found = _surest_spelling(found, template)
    return _agreed_pin(pages, found, template)


def without_own_number(
    file_stem: str, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """The loan of this file is never the customer's savings account.

    Loan papers print its number beside words such as "Account No." too. The file
    bears that number when the template has a column filled from the file name.
    """
    bears = any(
        f.derived == "file_name" and re.fullmatch(f.file_name_pattern or "", file_stem)
        for f in template.fields
    )
    accounts = {f.key for f in template.fields if f.type is FieldType.ACCOUNT}
    return [
        item
        for item in observations
        if not bears
        or item.column_key not in accounts
        or re.sub(r"\D", "", item.text) != file_stem
    ]


def _without_town_as_line(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Town - 600001" is the end of an address, never its door number or street.

    It stays when nothing else tells the town or the PIN code of the file.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    told = {item.column_key for item in observations}
    if parts.city not in told or parts.pin not in told:
        return list(observations)
    return [
        item
        for item in observations
        if item.column_key not in parts.lines or not _TOWN_AND_PIN.match(item.text)
    ]


# At most three words without a digit, then a PIN code and nothing else.
_TOWN_AND_PIN = re.compile(r"^\W*(?:[^\W\d]+\W+){1,3}\d{3}\s?\d{3}\W*$")


def _without_misplaced(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Without values that cannot be an answer to their column, whatever the model said.

    A company's own phone number, a list of charges as the interest rate, a place as
    the kind of business, a printed rating as an address, and an address on a card
    of which the closer look found no part.
    """
    parts = template.address_parts
    address = {*parts.lines, parts.city, parts.pin, parts.state} if parts else set()
    rates = {f.key for f in template.fields if "interest_rate" in f.validators}
    phones = {f.key for f in template.fields if f.type is FieldType.PHONE_IN}
    activities = {f.key for f in template.fields if f.prefer_fuller}
    places = {
        word
        for item in observations
        if parts and item.column_key in (parts.city, parts.state)
        for word in _WORD.findall(item.text.lower())
    }
    streets = {
        compact_text(word)
        for item in observations
        if parts and item.column_key in address
        for word in item.text.split()
    }
    on_card: dict[int, list[FieldObservation]] = {}
    for item in observations:
        if item.column_key in address and item.page_type == "id_card":
            on_card.setdefault(item.page_index, []).append(item)
    lost = {
        page
        for page, items in on_card.items()
        if all(item.second_look in _NOT_CONFIRMED for item in items)
    }

    def misplaced(item: FieldObservation) -> bool:
        key, heading = item.column_key, f"{item.section_id or ''} {item.pdf_label}"
        words = _WORD.findall(item.text.lower())
        return (
            (key in phones and _COMPANY_LINE.search(heading.replace("_", " ")))
            or (key in rates and item.text.count("%") > 1 and "+" not in item.text)
            or (key in activities and bool(words) and set(words) <= places)
            or (
                key in activities
                and any(ch.isdigit() for ch in item.text)
                and _share({compact_text(w) for w in item.text.split()}, streets)
                >= _SAME_PLACE
            )
            or (key in address and _is_rating(item, headings))
            or (key in address and item.page_index in lost)
        ) not in (None, False)

    headings = {
        (index, compact_text(text.value)): f"{text.section} {text.label}"
        for index, texts in pages
        for text in texts
    }
    return [item for item in observations if not misplaced(item)]


def _share(words: set[str], known: set[str]) -> float:
    return len(words & known) / len(words) if words else 0.0


def _is_rating(item: FieldObservation, headings: Mapping[tuple[int, str], str]) -> bool:
    """ "Good" beside "Locality (Good/Average/Bad)": one of the printed choices."""
    own = compact_text(item.text)
    choices = re.split(r"[/()]", headings.get((item.page_index, own), ""))
    return len(choices) > _FEW and own in {compact_text(c) for c in choices}


def _without_office_on_card(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A staff card prints the employer's address: it is not another home.

    Known by an address line that the form gives under its office heading.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    at_work = [
        item.text
        for item in observations
        if item.column_key in parts.lines
        and item.page_type != "id_card"
        and _OFFICE.search((item.section_id or "").replace("_", " "))
    ]
    address = {*parts.lines, parts.city, parts.pin, parts.state}
    cards = {
        item.page_index
        for item in observations
        if item.page_type == "id_card"
        and item.column_key in parts.lines
        and len(compact_text(item.text)) >= _WHOLE_LINE
        and any(_alike(item.text, text) >= _SAME_PLACE for text in at_work)
    }
    return [
        item
        for item in observations
        if item.page_index not in cards or item.column_key not in address
    ]


_OFFICE = re.compile(r"\b(?:office|employer|company|business)\b", re.IGNORECASE)
_WHOLE_LINE = 8  # letters and digits: shorter texts are alike by chance
_WORD = re.compile(r"[^\W\d_]+")
_NOT_CONFIRMED = ("unclear", "not_found")
_COMPANY_LINE = re.compile(
    r"\b(?:call (?:us|at)|contact us|customer (?:care|service)|help ?(?:line|desk)|"
    r"toll free)\b",
    re.IGNORECASE,
)


def _sure(item: FieldObservation) -> float:
    return item.model_confidence or 0.0


def _with(
    item: FieldObservation, spec: FieldSpec, text: str, note: str | None = None
) -> FieldObservation:
    context = ValidationContext(
        column_key=spec.key,
        document_id="same-file",
        page_types=(item.page_type,) if item.page_type else (),
    )
    update: dict[str, object] = {
        "column_key": spec.key,
        "text": text,
        "validator_results": run_validators(spec.validators, text, context),
    }
    if note:
        update["doubt"] = note
    return item.model_copy(update=update)


def _area_codes(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """An STD code in its own box of a telephone line, when no field was named."""
    phone = next((f for f in template.fields if f.area_code_into), None)
    code = template.field(phone.area_code_into or "") if phone else None
    if phone is None or code is None:
        return []
    beside = {
        (item.page_index, item.section_id): item
        for item in observations
        if item.column_key == phone.key
    }
    result = []
    for index, texts in pages:
        for text in texts:
            if text.asked_field or not _AREA_CODE.fullmatch(text.value.strip()):
                continue
            for (page, section), item in beside.items():
                if page == index and compact_text(section or "") == compact_text(
                    text.section
                ):
                    model = {"model_confidence": text.model_confidence}
                    result.append(
                        _with(item, code, text.value).model_copy(update=model)
                    )
    return result


def _written_role(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Borrower" printed beside the customer's own name says what they are."""
    spec = template.field("customer_type")
    names = [
        item
        for item in observations
        if item.column_key in template.same_person_names
        and not is_secondary(item, template, _spec(template, item))
    ]
    if spec is None:
        return []
    for item in names:
        label = item.pdf_label or ""
        if (
            _BORROWER.search(label)
            and not _OTHER_ROLE.search(f"{label} {item.section_id or ''}")
            and any(
                other.page_index != item.page_index
                and _sure(other) >= _SURE
                and _alike(item.text, other.text) >= _SAME_PERSON
                for other in names
            )
        ):
            role = _with(item, spec, "Borrower")
            return [role.model_copy(update={"in_place": True})]
    return []


def _spec(template: TemplateConfig, item: FieldObservation) -> FieldSpec:
    spec = template.field(item.column_key)
    assert spec is not None
    return spec


def _alike(left: str, right: str) -> float:
    return SequenceMatcher(None, compact_text(left), compact_text(right)).ratio()


def _without_fragments(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Of "goods trad" and a surer "sample goods trading", only the second."""
    fuller = {f.key for f in template.fields if f.prefer_fuller}

    def is_part(item: FieldObservation) -> bool:
        own = compact_text(item.text)
        return item.column_key in fuller and any(
            other.column_key == item.column_key
            and own != compact_text(other.text)
            and own in compact_text(other.text)
            and _sure(other) >= _SURE
            for other in observations
        )

    note = "A FULLER ANSWER WAS READ"
    return [
        item.model_copy(update={"doubt": item.doubt or note}) if is_part(item) else item
        for item in observations
    ]


def _place_without_note(
    item: FieldObservation, template: TemplateConfig
) -> FieldObservation:
    """ "Chennai (M)": the bracket is no part of the name of the town."""
    parts = template.address_parts
    if parts is None or item.column_key != parts.city:
        return item
    text = _IN_BRACKETS.sub("", item.text)
    return _with(item, _spec(template, item), text) if text != item.text else item


def _number_alone(item: FieldObservation, template: TemplateConfig) -> FieldObservation:
    """ "23456789.": a full stop behind a phone number is no part of it."""
    spec = _spec(template, item)
    text = item.text.strip(" .,;")
    if spec.type is not FieldType.PHONE_IN or text == item.text:
        return item
    return _with(item, spec, text)


def _known_state(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A misspelled state takes the one like it that was read elsewhere in the file."""
    parts = template.address_parts
    if parts is None or not parts.state:
        return list(observations)
    states = [item for item in observations if item.column_key == parts.state]
    good = {
        normalise_place(item.text): item.text
        for item in states
        if all(check.passed for check in item.validator_results)
        and normalise_place(item.text)
    }

    def settled(item: FieldObservation) -> FieldObservation:
        if item.column_key != parts.state or all(
            check.passed for check in item.validator_results
        ):
            return item
        own = compact_text(item.text)
        like = {
            text
            for text in good.values()
            if edit_distance(own, compact_text(text)) == 1
            or (len(own) >= _FEW and compact_text(text).startswith(own))
        }
        if len({compact_text(text) for text in like}) != 1:
            return item
        note = f"READ HERE AS {item.text}, ELSEWHERE AS WRITTEN"
        return _with(item, _spec(template, item), min(like), note)

    return [settled(item) for item in observations]


_FEW = 3


def _surest_spelling(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """One odd letter in a street or e-mail address: the surer reading counts."""
    limits = {f.key: 2 for f in template.fields if f.type is FieldType.EMAIL}
    if template.address_parts is not None:
        limits |= dict.fromkeys(template.address_parts.lines, 1)

    def limit_of(item: FieldObservation) -> float:
        # A street takes another spelling only from a sure reading.
        return 0.0 if limits[item.column_key] > 1 else _SURE

    def digits(text: str) -> str:
        return re.sub(r"\D", "", text)

    def settled(item: FieldObservation) -> FieldObservation:
        limit, own = limits.get(item.column_key), compact_text(item.text)
        if limit is None or len(own) < _LONG:
            return item
        better = [
            other
            for other in observations
            if other.column_key == item.column_key
            and _sure(other) >= max(_sure(item) + _CLEARLY_SURER, limit_of(item))
            and digits(other.text) == digits(item.text)
            and 1 <= edit_distance(own, compact_text(other.text)) <= limit
        ]
        if not better:
            return item
        text = max(better, key=_sure).text
        return _with(item, _spec(template, item), text, f"READ HERE AS {item.text}")

    return [settled(item) for item in observations]


def _agreed_pin(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A PIN the closer look could not confirm, one digit from one read twice.

    Neighbouring areas differ by one digit as well, so a confirmed PIN stays.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    places: dict[str, set[tuple[int, str]]] = {}
    for index, texts in pages:
        for text in texts:
            for pin in _PIN.findall(text.value):
                places.setdefault(compact_text(pin), set()).add(
                    (index, compact_text(text.section))
                )

    def settled(item: FieldObservation) -> FieldObservation:
        own = compact_text(item.text)
        if (
            item.column_key != parts.pin
            or item.second_look not in ("unclear", "not_found")
            or len(places.get(own, ())) >= _WITNESSES
        ):
            return item
        like = [
            pin
            for pin, seen in places.items()
            if len(seen) >= _WITNESSES and edit_distance(pin, own) == 1
        ]
        if len(like) != 1:
            return item
        return _with(item, _spec(template, item), like[0], f"READ HERE AS {item.text}")

    return [settled(item) for item in observations]


def typed_copy_first(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    page_types: Mapping[int, str | None],
) -> list[FieldObservation]:
    """The home address from a clearly read copy, where the form's own is unsure.

    A bill, statement or card often shows the same address in print. It is the same
    one when its PIN code is there and one of its lines is like a line of the form.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    keys = {*parts.lines, parts.pin}
    home = [
        item
        for item in observations
        if item.column_key in keys
        and not item.off_route
        and not is_secondary(item, template, _spec(template, item))
    ]
    # Its form page is the one with its PIN code; other pages may hold loose words.
    form = next((i.page_index for i in home if i.column_key == parts.pin), None)
    lines = [
        item
        for item in home
        if item.column_key in parts.lines and item.page_index == form
    ]
    if not lines or any(
        _sure(item) >= _SURE for item in lines if item.column_key == parts.lines[0]
    ):
        return list(observations)
    pins = {compact_text(item.text) for item in home if item.column_key == parts.pin}
    printed = _printed_label(pages, lines, pins, form)
    if printed is not None:
        return _from_label(printed, observations, home, template, page_types)
    for index, texts in pages:
        for _, run in groupby(
            texts, key=lambda t: (compact_text(t.section), compact_text(t.label))
        ):
            block = list(run)
            copied = _copy_of(block, lines, pins)
            if copied is None or any(item.page_index == index for item in lines):
                continue
            new = [
                _copied(text, spec, words, index, page_types.get(index))
                for key, (text, words) in zip(parts.lines, copied, strict=False)
                if (spec := template.field(key)) is not None
            ]
            taken = {item.column_key for item in new}
            note = f"ANOTHER READING IS CLEARER, ON PAGE {index + 1}"
            return [
                item.model_copy(update={"doubt": note})
                if any(item is old for old in home) and item.column_key in taken
                else item
                for item in observations
            ] + new
    return list(observations)


_KEY = re.compile(
    r"\b(address|city|landmark|pin[ -]?code|alternative phone|phone|mobile|extn)\b"
    r"\s*(?:no\.?)?\s*[:.]?\s*",
    re.IGNORECASE,
)
Printed = tuple[int, TranscribedText, dict[str, str], list[str]]


def _printed_label(
    pages: Pages,
    lines: Sequence[FieldObservation],
    pins: set[str],
    form: int | None,
) -> Printed | None:
    """The sticker "ADDRESS: … CITY: … PIN-CODE: … PHONE: …" of a home report.

    It is typed from the same form, so it must have the form's PIN code and be read
    more surely than the handwriting; its words are cut into lines as on the form.
    """
    written = [
        text.value
        for index, texts in pages
        if index == form
        for text in texts
        if text.asked_field in {item.column_key for item in lines}
        and any(
            compact_text(text.section) == compact_text(item.section_id or "")
            for item in lines
        )
    ]
    best: Printed | None = None
    for index, texts in pages:
        for text in texts:
            if "residen" not in f"{text.section} {text.label}".lower():
                continue
            cut = _KEY.split(text.value)
            told: dict[str, str] = {}
            for key, value in zip(cut[1::2], cut[2::2], strict=True):
                told.setdefault(compact_text(key), value.strip(" .,;"))
            street = told.get("address", "")
            sure = text.model_confidence or 0.0
            if (
                len(told) < _FEW
                or not re.match(r"\W*(?:no\W*)?\d", street, re.IGNORECASE)
                or not any(
                    edit_distance(compact_text(told.get("pincode", "")), pin) <= 1
                    for pin in pins
                )
                or sure <= max((_sure(i) for i in lines[:1]), default=0.0)
                or (best is not None and sure <= (best[1].model_confidence or 0.0))
            ):
                continue
            pieces = _cut_like(street, written)
            if pieces is not None:
                best = (index, text, told, pieces)
    return best


def _cut_like(street: str, written: Sequence[str]) -> list[str] | None:
    """The door number, then the rest cut where the form begins its second line."""
    door, *rest = street.split()
    if len(rest) < _WITNESSES:
        return None
    if len(written) < _WITNESSES:
        return [door, " ".join(rest)]
    options = [
        (
            _alike(" ".join([door, *rest[:cut]]), written[0])
            + _alike(" ".join(rest[cut:]), written[1]),
            cut,
        )
        for cut in range(1, len(rest))
    ]
    likeness, cut = max(options)
    if likeness < 2 * _SAME_PERSON:
        return None
    return [door, " ".join(rest[:cut]), " ".join(rest[cut:])]


def _from_label(
    printed: Printed,
    observations: Sequence[FieldObservation],
    home: Sequence[FieldObservation],
    template: TemplateConfig,
    page_types: Mapping[int, str | None],
) -> list[FieldObservation]:
    index, text, told, pieces = printed
    parts = template.address_parts
    assert parts is not None
    values = dict(zip(parts.lines, pieces, strict=False))
    if re.fullmatch(r"\d{8}", told.get("phone", "")):
        values[parts.landline] = told["phone"]
    new = [
        _copied(text, spec, words, index, page_types.get(index))
        for key, words in values.items()
        if (spec := template.field(key)) is not None
    ]
    note = f"THE PRINTED LABEL ON PAGE {index + 1} IS CLEARER"

    def replaced(item: FieldObservation) -> bool:
        if item.column_key in parts.lines:
            return any(item is old for old in home)
        return (
            item.column_key == parts.landline
            and parts.landline in values
            and _sure(item) < _SURE
            and not is_secondary(item, template, _spec(template, item))
        )

    return [
        item.model_copy(update={"doubt": note}) if replaced(item) else item
        for item in observations
    ] + new


def _copy_of(
    block: Sequence[TranscribedText],
    lines: Sequence[FieldObservation],
    pins: set[str],
) -> list[tuple[TranscribedText, str]] | None:
    """Door, street and area lines of a typed address, when it is this address."""
    if "address" not in compact_text(block[0].label) or any(
        (text.model_confidence or 0.0) < _SURE for text in block
    ):
        return None
    pin = next((t.value for t in block if _PIN.fullmatch(t.value.strip())), None)
    if pin is None or not any(
        edit_distance(compact_text(pin), known) <= 1 for known in pins
    ):
        return None
    start = next(
        (i for i, t in enumerate(block) if re.search(r"\d", t.value)), len(block)
    )
    body = [
        t
        for t in block[start:]
        if t.asked_field != "address_city"
        and not _PIN.fullmatch(t.value.strip())
        and known_states().canonical(t.value) is None
    ]
    if len(body) < _FEW or not any(
        _alike(text.value, line.text) >= _SAME_PLACE
        for text in body[1:]
        for line in lines
    ):
        return None
    rest = ", ".join(text.value.strip(" ,.") for text in body[2:])
    return [(body[0], body[0].value), (body[1], body[1].value), (body[2], rest)]


def tidy_lines(rows: Sequence[Row], template: TemplateConfig) -> list[Row]:
    """Without the printed word "Landmark", and without a part that is said twice."""
    parts = template.address_parts
    if parts is None:
        return list(rows)
    result: list[Row] = []
    for row in rows:
        updated = dict(row)
        for key in parts.lines:
            cell = updated.get(key)
            if cell is None or not cell.value:
                continue
            pieces = [
                _LANDMARK.sub("", piece).strip() for piece in cell.value.split(",")
            ]
            kept = [
                piece
                for i, piece in enumerate(pieces)
                if piece
                and not any(
                    len(compact_text(piece)) >= _FEW
                    and compact_text(other).startswith(compact_text(piece))
                    for other in pieces[i + 1 :]
                )
                and not any(
                    _NEAR.match(piece)
                    and _NEAR.match(other)
                    and _alike(_NEAR.sub("", piece), _NEAR.sub("", other))
                    >= _SAME_PLACE
                    for other in pieces[:i]
                )
            ]
            text = ", ".join(kept)
            if compact_text(text) != compact_text(cell.value):
                note = f"READ AS: {cell.value}"
                updated[key] = cell.model_copy(
                    update={
                        "value": text,
                        "reason": f"{cell.reason}; {note}" if cell.reason else note,
                    }
                )
        result.append(updated)
    return result


_NEAR = re.compile(r"\s*(?:near|nr|opp|opposite|behind)\b[\s.:-]*", re.IGNORECASE)
_LANDMARK = re.compile(r"^\s*landmark[\s:.-]*", re.IGNORECASE)


def _copied(
    text: TranscribedText, spec: FieldSpec, words: str, index: int, kind: str | None
) -> FieldObservation:
    base = FieldObservation(
        column_key=spec.key,
        region_id=f"copy:{index}:{spec.key}",
        page_index=index,
        bbox=text.value_box or text.piece,
        pdf_label=text.label,
        text=words,
        confidence=0.0,
        anchored=True,
        page_type=kind,
        in_place=True,
        model_confidence=text.model_confidence,
    )
    return _with(base, spec, words)
