"""One address as a whole: its blocks, and the parts that belong together.

A form asks for a home and a workplace with the same labels ("PIN Code", "City").
Before the rows are planned, a block that repeats a known office address is given to
the office, and PIN codes written inside an address are taken out. Afterwards each
row is checked in itself: a PIN of another state gives way to a reading that fits,
and what the PIN or city settles by public tables is filled in. Everything filled in
this way says so in its note and stays for a person to check.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from torus.config.schemas import (
    AddressParts,
    Cardinality,
    FieldSpec,
    TemplateConfig,
)
from torus.core.models import (
    WORKED_OUT_LABEL,
    Evidence,
    FieldValue,
    TranscribedText,
    ValidationContext,
)
from torus.core.protocols import Row
from torus.core.types import FieldStatus, FieldType
from torus.mapping.answers import edit_distance, words
from torus.mapping.english import OTHER_SCRIPT
from torus.mapping.llm_mapper import contested, is_secondary
from torus.mapping.rows import (
    MAIN_ADDRESS_GROUP,
    FieldObservation,
    PlannedRow,
    further_homes,
    names_place,
)
from torus.readers.general_vlm.transcription import carry_sections, section_key
from torus.validate.format import plain_landline
from torus.validate.lookup import (
    BigCity,
    big_cities,
    district_named,
    is_pin_area,
    known_states,
    normalise_place,
    state_of_district,
    state_of_pin,
    std_codes,
)
from torus.validate.registry import run_validators

NOTE_FROM_PIN = "NOT READ: WORKED OUT FROM THE PIN CODE"
NOTE_FROM_DISTRICT = "NOT READ: WORKED OUT FROM THE DISTRICT"
NOTE_FROM_CITY = "NOT READ: WORKED OUT FROM THE CITY"
NOTE_PIN_FITS = "THE PIN THAT FITS THE STATE"
NOTE_PIN_DOUBT = "THIS PIN IS IN ANOTHER STATE"
NOTE_CITY_CODE = "STD CODE OF THE CITY"
NOTE_LANDMARK = "WITH THE LANDMARK"
NOTE_SPLIT = "SPLIT FROM ONE TEXT"
NOTE_DISTRICT = "THE DISTRICT OF THIS ADDRESS"
NOTE_TOWN = "WITH THE TOWN"
NOTE_DOOR = "THE NUMBER OTHER PLACES GIVE FOR THIS STREET"
NOTE_DOOR_TWICE = "THE HOUSE NUMBER IS IN LINE 1"
NOTE_REPEAT = "LEFT OUT, SAYS THE SAME AS ANOTHER COLUMN"

_UNKNOWN = "unknown"
_PIN = re.compile(r"(?<!\d)([1-9]\d{2})\s?(\d{3})(?!\d)")
_ZONE = re.compile(r"([^\W\d_]+(?:\s[^\W\d_]+)?)[\s.,:\-]*(\d{1,3})\s*[.,)]*\s*$")
_SHORT_FORM = 3  # "Ch" and "Kol" also have other meanings
_ALIKE = 0.8
_SAME_TEXT = 0.9
_SPACED_NUMBER = re.compile(r"\d[\d\s.\-]*\d")
_CLEAR = 0.5
_LANDMARK_LETTERS = 3  # a name such as T.V.S.
_FULL_NUMBER_DIGITS = 8
_WITH_AREA_CODE = 10  # without the leading 0
_FEW_LETTERS = 4  # an area name, not a stray letter
_LONG_STREET = 6
_TWO_PLACES = 2
_ALIKE = 0.65  # one handwritten place name, read twice
# "D.No. 12/3-4": at most a short word before the number, and nothing behind it.
_DOOR_FIRST = re.compile(r"(?:[A-Za-z]{1,5}[.: ]*){0,2}#?\s*\d[\w/ -]*", re.ASCII)

_Key = tuple[int, str, str, str]


def _compact(text: str | None) -> str:
    return words(text or "").replace(" ", "")


def _alike(left: str, right: str) -> bool:
    a, b = _compact(left), _compact(right)
    return bool(a and b) and (
        a in b or b in a or SequenceMatcher(None, a, b).ratio() >= _ALIKE
    )


def _same_door(text: str, known: str) -> bool:
    """The same house number, and the shorter text is inside the longer one."""
    a, b = _compact(text), _compact(known)
    if len(a) > len(b):
        a, b = b, a
    first = [re.search(r"\d+", t) for t in (text, known)]
    if first[0] is None or first[1] is None or first[0][0] != first[1][0]:
        return False
    return sum(ch.isalpha() for ch in a) >= 3 and (
        a in b or SequenceMatcher(None, a, b[: len(a)]).ratio() >= _ALIKE
    )


def _checked(
    item: FieldObservation, spec: FieldSpec, text: str, label: str | None
) -> FieldObservation:
    context = ValidationContext(
        column_key=spec.key,
        document_id="",
        page_types=(item.page_type,) if item.page_type else (),
    )
    return item.model_copy(
        update={
            "column_key": spec.key,
            "text": text,
            "pdf_label": label,
            "region_id": f"{item.region_id}>{spec.key}",
            "validator_results": run_validators(spec.validators, text, context),
            "second_reader_agrees": None,
        }
    )


def prepare_addresses(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    parts = template.address_parts
    if parts is None:
        return list(observations)
    joined = (
        _parts_in_order(pages, observations, template, parts)
        if template.asked
        else observations
    )
    moved = _office_blocks(pages, joined, template, parts)
    moved = _plain_numbers(moved, template, parts)
    moved = _landmark_blocks(pages, moved, template, parts)
    moved = _whole_on_card(pages, moved, template, parts)
    moved = _whole_on_form(pages, moved, template, parts)
    moved = _whole_in_further_home(pages, moved, template, parts)
    moved = _taken_out_of_text(moved, template, parts)
    return [*moved, *_districts_beside(pages, moved, template, parts)]


def _parts_in_order(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """One address that the model returned in pieces, put back over the lines.

    Answers that follow each other in one block and name the same line twice are not
    rival readings but parts of it. They keep their order: the first part is line 1,
    the last one the area, the rest the street. Two parts of a landmark are joined.
    """
    specs = [template.field(key) for key in parts.lines]
    landmarks = {_compact(label) for label in parts.landmark_labels}
    printed = {
        _compact(label) for spec in specs if spec is not None for label in spec.synonyms
    }
    result = list(observations)
    for index, texts in pages:
        runs: list[list[TranscribedText]] = []
        before: tuple[object, ...] | None = None
        for text in carry_sections(texts):
            if text.second_look == "doubted" or _compact(text.value) in printed:
                continue  # corrected further down, or only the form's own label
            block: tuple[object, ...] | None = None
            if text.asked_field in parts.lines and text.second_look != "changed":
                landmark = _compact(text.label) in landmarks
                block = (section_key(text.section), text.piece, landmark)
            if block is not None and block == before:
                runs[-1].append(text)
            elif block is not None:
                runs.append([text])
            before = block
        for run in runs:
            named = {(t.asked_field, _compact(t.value)) for t in run}
            if len(named) == len({field for field, _ in named}):
                continue  # each line was read once
            values = list(dict.fromkeys(t.value.strip(" ,") for t in run))
            joined = ", ".join(values)
            if any(
                _compact(a) in _compact(b) for a in values for b in values if a != b
            ) or OTHER_SCRIPT.search(joined):
                continue  # the same words twice, not two parts
            if _compact(run[0].label) in landmarks:
                placed = [(template.field(run[0].asked_field or ""), joined)]
            elif any(c.isdigit() for c in values[0]):
                *street, last = values[1:]
                lines = [values[0], *([", ".join(street)] if street else []), last]
                placed = list(zip(specs, lines, strict=False))
            else:
                continue
            section = section_key(run[0].section)
            old = [
                item
                for item in result
                if item.page_index == index
                and (item.section_id or _UNKNOWN) == section
                and (item.column_key, _compact(item.text)) in named
                and words(item.pdf_label or "") in {words(t.label) for t in run}
            ]
            if not old:
                continue
            gone = {id(item) for item in old}
            result = [item for item in result if id(item) not in gone]
            result += [
                _checked(old[0], spec, value, run[0].label)
                for spec, value in placed
                if spec is not None
            ]
    return result


def _landmark_blocks(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """A landmark read without a heading belongs to the address it stands in.

    That is the block of the address answer just before it, or the only block in
    that part of the page. Between two blocks nothing is assumed.
    """
    labels = {_compact(label) for label in parts.landmark_labels}
    address = {
        (i.page_index, words(i.pdf_label or ""), _compact(i.text))
        for i in observations
        if i.column_key in (*parts.lines, parts.city, parts.pin, parts.state)
        and _compact(i.pdf_label) not in labels
    }
    block_of: dict[tuple[int, str], str] = {}
    for index, texts in pages:
        carried = carry_sections(texts)
        for number, text in enumerate(carried):
            if (
                _compact(text.label) not in labels
                or section_key(text.section) != _UNKNOWN
            ):
                continue
            headed = [
                (at, section_key(other.section))
                for at, other in enumerate(carried)
                if other.piece == text.piece
                and (index, words(other.label), _compact(other.value)) in address
                and section_key(other.section) != _UNKNOWN
            ]
            found = {s for at, s in headed if at == number - 1} or {
                s for _, s in headed
            }
            has_one = {
                section_key(o.section) for o in carried if _compact(o.label) in labels
            }
            if len(found) == 1 and not found & has_one:
                block_of[index, _compact(text.value)] = found.pop()
    return [
        item.model_copy(
            update={"section_id": block_of[item.page_index, _compact(item.text)]}
        )
        if (item.section_id or _UNKNOWN) == _UNKNOWN
        and _compact(item.pdf_label) in labels
        and (item.page_index, _compact(item.text)) in block_of
        else item
        for item in observations
    ]


def _whole_on_card(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """The English address of a card that the model named whole for every line.

    It was set aside as unsplit. Without any other English line on that card it is
    used as the first line, and ``_split_whole`` gives each part its column.
    """
    result = list(observations)
    spec = template.field(parts.lines[0])
    for index, texts in pages:
        here = [i for i in observations if i.page_index == index]
        if (
            spec is None
            or not here
            or here[0].page_type not in template.address_row_page_types
            or any(
                i.column_key in parts.lines and not OTHER_SCRIPT.search(i.text)
                for i in here
            )
        ):
            continue
        whole = [
            text
            for text in texts
            if text.asked_field in parts.lines
            and not OTHER_SCRIPT.search(text.value)
            and _PIN.search(text.value)
        ]
        if not whole:
            continue
        best = max(whole, key=lambda t: t.model_confidence or 0.0)
        result.append(_from_text(best, here[0], spec, best.value.strip(), best.label))
    return result


def _whole_on_form(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """Fills a gap from a home address that the model read as one text.

    Only when no page but a card gives a first line. Its door number is used. The
    rest is used too when no other line was read; otherwise the lines have to
    resemble it, or they are of another place and nothing is mixed.
    """
    specs = [template.field(key) for key in parts.lines]
    first = specs[0]
    if first is None or len(parts.lines) < _TWO_PLACES:
        return list(observations)
    landmarks = {_compact(label) for label in parts.landmark_labels}
    homes = [
        item
        for item in observations
        if item.column_key in parts.lines
        and not item.doubtful_page
        and item.page_type not in template.address_row_page_types
        and not is_secondary(item, template, first)
        and _compact(item.pdf_label) not in landmarks
    ]
    if any(item.column_key == parts.lines[0] for item in homes):
        return list(observations)
    beside = {item.page_index: item for item in observations if not item.doubtful_page}
    found: list[tuple[int, float, FieldObservation, str, list[str]]] = []
    for index, texts in pages:
        here = beside.get(index)
        if here is None or here.page_type not in first.look_in:
            continue
        if here.page_type in template.address_row_page_types:
            continue
        for text in carry_sections(texts):
            pieces = [p.strip(" .") for p in text.value.split(",") if p.strip(" .")]
            while len(pieces) > 1 and _is_town_or_pin(pieces[-1]):
                pieces.pop()  # they have columns of their own
            door = _DOOR_FIRST.fullmatch(pieces[0]) if pieces else None
            if (
                text.asked_field not in parts.lines
                or door is None
                or "," not in text.value
                or OTHER_SCRIPT.search(text.value)
            ):
                continue
            item = _from_text(text, here, first, pieces[0], text.label)
            if not is_secondary(item, template, first):
                rank = first.look_in.index(here.page_type)
                found.append(
                    (
                        rank,
                        -(text.model_confidence or 0.0),
                        item,
                        text.label,
                        pieces[1:],
                    )
                )
    if not found:
        return list(observations)
    _, _, item, label, rest = min(found, key=lambda entry: entry[:2])
    result = [*observations, item]
    if not homes:
        placed = [", ".join(rest[:-1]), rest[-1]] if len(rest) > 1 else rest
        for spec, value in zip(specs[1:], placed, strict=False):
            if spec is not None and value:
                result.append(_checked(item, spec, value, label))
        return result
    alike = any(
        SequenceMatcher(None, _compact(line.text), _compact(piece)).ratio() >= _ALIKE
        for line in homes
        for part in rest
        for piece in re.split(r"[.;]", part)  # a comma is easily read as a dot
        if piece.strip()
    )
    return result if alike else list(observations)


def _is_town_or_pin(text: str) -> bool:
    return (
        re.fullmatch(r"(?:pin\W*)?\d{3}\s?\d{3}", text, re.IGNORECASE) is not None
        or normalise_place(text) in big_cities()
        or known_states().canonical(text) is not None
    )


def _whole_in_further_home(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """The parents' or permanent address, read as one text with commas.

    Only under its own heading, when no line of that block was read, and only with a
    house number in front: that is line 1, the last part is the area, the rest the
    street.
    """
    specs = [template.field(key) for key in parts.lines]
    first = specs[0]
    result = list(observations)
    if first is None or len(specs) < _TWO_PLACES:
        return result
    homes = set(further_homes(template))
    landmarks = {_compact(label) for label in parts.landmark_labels}
    beside = {item.page_index: item for item in observations if not item.doubtful_page}
    has_lines = {
        (item.page_index, item.section_id)
        for item in observations
        if item.column_key in parts.lines and _compact(item.pdf_label) not in landmarks
    }
    for index, texts in pages:
        here = beside.get(index)
        if here is None or here.page_type not in first.look_in:
            continue
        for text in carry_sections(texts):
            block = (index, section_key(text.section))
            pieces = [p.strip(" .") for p in text.value.split(",") if p.strip(" .")]
            if (
                text.asked_field not in parts.lines
                or not homes & set(block[1].split("_"))
                or block in has_lines
                or len(pieces) < _TWO_PLACES
                or _DOOR_FIRST.fullmatch(pieces[0]) is None
                or OTHER_SCRIPT.search(text.value)
            ):
                continue
            has_lines.add(block)
            item = _from_text(text, here, first, pieces[0], text.label)
            result.append(item)
            *street, last = pieces[1:]
            placed = [", ".join(street), last] if street else [last]
            for spec, value in zip(specs[1:], placed, strict=False):
                if spec is not None:
                    result.append(_checked(item, spec, value, text.label))
    return result


def _from_text(
    text: TranscribedText,
    beside: FieldObservation,
    spec: FieldSpec,
    value: str,
    label: str,
) -> FieldObservation:
    """An answer of this page that had no observation of its own yet."""
    item = beside.model_copy(
        update={
            "bbox": text.value_box or text.piece,
            "section_id": section_key(text.section),
            "model_confidence": text.model_confidence,
            "second_look": text.second_look,
            "off_route": False,
        }
    )
    return _checked(item, spec, value, label)


def _districts_beside(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """District names written in the same block as an address, as city readings."""
    spec = template.field(parts.city)
    if spec is None or not parts.city_is_district or template.only_written:
        return []
    blocks: dict[tuple[int, str], FieldObservation] = {}
    for item in observations:
        if item.column_key in parts.lines and not item.doubtful_page:
            blocks.setdefault((item.page_index, item.section_id or _UNKNOWN), item)
    result: list[FieldObservation] = []
    for index, texts in pages:
        for text in carry_sections(texts):
            beside = blocks.get((index, section_key(text.section)))
            if beside is None:
                continue
            for piece in [text.value, *text.value.split(",")]:
                name = _PIN.sub("", piece).strip(" .,-:")
                labelled = " district " in f" {words(text.label)} "
                if name and (labelled or district_named(name, None)):
                    result.append(
                        _from_text(text, beside, spec, name, WORKED_OUT_LABEL)
                    )
                    break
                if name and _PIN.search(piece):  # "NAME - 600001", maybe misread
                    result.append(
                        _from_text(text, beside, spec, name, WORKED_OUT_LABEL)
                    )
                    break
    return [i for i in result if all(r.passed for r in i.validator_results)]


def _office_blocks(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """A block whose heading was not read, when its address is a known office's."""
    if not template.address_row_sections:
        return list(observations)
    place = template.address_row_sections[0]
    homes_too = further_homes(template)
    workplaces = [
        word
        for word in template.address_row_sections
        if word.casefold() not in homes_too
    ]
    home = {words(w) for w in template.main_address_words}
    others = {words(w) for w in template.secondary_sections}

    def says(section: str, names: set[str]) -> bool:
        return any(f" {name} " in f" {words(section)} " for name in names)

    def key_of(item: FieldObservation) -> _Key:
        return (
            item.page_index,
            item.section_id or _UNKNOWN,
            words(item.pdf_label or ""),
            _compact(item.text),
        )

    first_line = [i for i in observations if i.column_key == parts.lines[0]]
    offices = {
        item.text
        for item in first_line
        if names_place(item, workplaces) and not says(item.pdf_label or "", home)
    }
    homes = {
        item.text
        for item in first_line
        if item.text not in offices
        and (says(item.pdf_label or "", home) or says(item.section_id or "", home))
    }
    if not offices:
        return list(observations)
    starts = {key_of(item) for item in first_line}
    movable = {
        key_of(item)
        for item in observations
        if (spec := template.field(item.column_key)) is not None
        and spec.cardinality is Cardinality.PER_ADDRESS
    }
    inside: set[_Key] = set()
    outside: set[_Key] = set()
    for index, texts in pages:
        piece = None
        open_block = False
        for text in carry_sections(texts):
            section = section_key(text.section)
            key = (index, section, words(text.label), _compact(text.value))
            if text.piece != piece:
                open_block, piece = False, text.piece
            named = says(section, home) or says(section, others)
            if key in starts:
                open_block = (
                    not named
                    and any(_same_door(text.value, office) for office in offices)
                    and not any(_same_door(text.value, one) for one in homes)
                )
            elif named:
                open_block = False
            if key in movable:
                (inside if open_block else outside).add(key)
    # Somebody who works at home gives one address twice: then nothing moves.
    left = [i.text for i in first_line if key_of(i) not in inside]
    left = [text for text in left if text not in offices]
    taken = [i.text for i in first_line if key_of(i) in inside]
    if not left or any(_alike(a, b) for a in taken for b in left):
        return list(observations)
    result: list[FieldObservation] = []
    for item in observations:
        key = key_of(item)
        if key not in inside or key not in movable:
            result.append(item)
            continue
        if key in outside:  # both addresses say this, such as the same city
            result.append(item)
        result.append(
            item.model_copy(
                update={"section_id": place, "region_id": f"{item.region_id}>{place}"}
            )
        )
    return result


def _plain_numbers(
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    spec = template.field(parts.landline)
    result: list[FieldObservation] = []
    for item in observations:
        if spec is not None and item.column_key == spec.key:
            number = plain_landline(item.text)
            if number is not None:
                item = _checked(item, spec, number, item.pdf_label)
        result.append(item)
    return result


def _city_in(text: str, full_names: set[str]) -> tuple[BigCity, str | None] | None:
    """A big city named in an address, and the PIN its postal zone stands for."""
    cities = big_cities()
    zone = _ZONE.search(text)
    if zone is not None:
        said = normalise_place(zone[1])
        for word in (said, said.split()[-1]):
            city = cities.get(word)
            if city is None or (
                len(word) <= _SHORT_FORM and city.name not in full_names
            ):
                continue
            return city, city.pin_prefix + zone[2].zfill(3)
    found = [
        city
        for word, city in cities.items()
        if len(word) > _SHORT_FORM
        and f" {word} " in f" {normalise_place(re.sub(r'[^A-Za-z]+', ' ', text))} "
    ]
    return (found[-1], None) if len({c.pin_prefix for c in found}) == 1 else None


def _taken_out_of_text(
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    parts: AddressParts,
) -> list[FieldObservation]:
    """City and PIN written inside an address, as further readings of the columns."""
    pin_spec, city_spec = template.field(parts.pin), template.field(parts.city)
    result = list(observations)
    if pin_spec is None or city_spec is None:
        return result
    full_names = {
        city.name
        for item in observations
        for word, city in big_cities().items()
        if len(word) > _SHORT_FORM
        and f" {word} " in f" {normalise_place(re.sub(r'[^A-Za-z]+', ' ', item.text))} "
    }
    told: set[int] = set()
    for item in observations:
        spec = template.field(item.column_key)
        if spec is None or spec.type is not FieldType.ADDRESS or item.doubtful_page:
            continue
        found = _city_in(item.text, full_names)
        written = _PIN.findall(item.text)
        pin = "".join(written[-1]) if written else (found[1] if found else None)
        if template.only_written and not written:
            pin = None  # "Kolkata - 29" is not a written PIN code
        if pin is not None and state_of_pin(pin) is not None:
            result.append(_checked(item, pin_spec, pin, WORKED_OUT_LABEL))
        if found is not None:
            zone = _ZONE.fullmatch(item.text.strip())
            label: str | None = WORKED_OUT_LABEL
            if (
                zone is not None
                and normalise_place(zone[1]) in big_cities()
                # "Ch-82" may be a door, "Chennai - 82" is not.
                and (item.column_key != parts.lines[0] or len(zone[1]) > _SHORT_FORM)
            ):
                told.add(id(item))  # "Kolkata - 29" alone is the city, not a line
                label = item.pdf_label
            result.append(_checked(item, city_spec, found[0].name, label))
    return [item for item in result if id(item) not in told]


def finish_addresses(
    rows: Sequence[Row],
    planned: Sequence[PlannedRow],
    template: TemplateConfig,
    pages: Sequence[tuple[int, Sequence[TranscribedText]]] = (),
) -> list[Row]:
    """Check and complete each row's address in itself."""
    parts = template.address_parts
    if parts is None:
        return list(rows)
    return [
        _finish(dict(row), plan, template, parts, pages)
        for row, plan in zip(rows, planned, strict=True)
    ]


def _finish(
    row: dict[str, FieldValue],
    plan: PlannedRow,
    template: TemplateConfig,
    parts: AddressParts,
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
) -> Row:
    if not any(row[k].value for k in (*parts.lines, parts.city, parts.pin)):
        return row
    _split_whole(row, parts)
    states = known_states()
    city = big_cities().get(normalise_place(row[parts.city].value or ""))
    state = states.canonical(row[parts.state].value or "")
    if state is None and city is not None and city.state:
        state = states.canonical(city.state)
    if template.only_written:
        _plain_digits(row, parts)
        door = parts.lines[0]
        read = row[door]
        _agreed_door(row, plan, parts, pages)
        if row[door].value != read.value and template.keep_doubtful_from is None:
            row[door] = contested(read, row[door])
        _finish_lines(row, plan, template, parts)
        return row
    _fit_pin(row, plan, parts, state, city)
    pin = _digits(row[parts.pin].value)
    pin_state = state_of_pin(pin)
    if states.canonical(row[parts.state].value or "") is None:
        if city is not None and city.state:
            _fill(row, parts.state, city.state, row[parts.city], NOTE_FROM_CITY)
        elif pin_state is not None:
            _fill(row, parts.state, pin_state, row[parts.pin], NOTE_FROM_PIN)
    _state_from_district(row, parts, pages)
    if not row[parts.city].value:
        named = {c.name: c for c in big_cities().values() if c.pin_prefix == pin[:3]}
        if len(named) == 1:
            _fill(row, parts.city, next(iter(named)), row[parts.pin], NOTE_FROM_PIN)
    _plain_digits(row, parts)
    _fit_std_code(row, parts)
    _district_as_city(row, plan, template, parts)
    _agreed_door(row, plan, parts, pages)
    _finish_lines(row, plan, template, parts)
    return row


def _plain_digits(row: dict[str, FieldValue], parts: AddressParts) -> None:
    for key in (parts.pin, parts.landline):  # "600 048" is written 600048
        cell = row[key]
        if (
            cell.value
            and _SPACED_NUMBER.fullmatch(cell.value.strip())
            and all(check.passed for check in cell.validator_results)
        ):
            row[key] = cell.model_copy(update={"value": _digits(cell.value)})


def _state_from_district(
    row: dict[str, FieldValue],
    parts: AddressParts,
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
) -> None:
    """A "District" answer beside the address gives the state nobody wrote down.

    Only a district that one state has, and only when all of them say the same. With
    a known city or PIN code there is no need for it.
    """
    if row[parts.state].value or row[parts.pin].value:
        return
    home = {e.page_index for key in parts.lines for e in row[key].evidence}
    found: dict[tuple[str, str], tuple[int, TranscribedText]] = {}
    for index, texts in pages:
        for text in texts:
            if index not in home or " district " not in f" {words(text.label)} ":
                continue
            for piece in re.split(r"[,/;]", text.value):
                state, name = state_of_district(piece), district_named(piece, None)
                if state and name:
                    found.setdefault((name, state), (index, text))
    if len(found) != 1:
        return
    ((name, state), (index, text)) = next(iter(found.items()))
    row[parts.state] = FieldValue(
        column_key=parts.state,
        value=state,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=[
            Evidence(
                region_id=f"text:{index}:{words(text.label)}",
                page_index=index,
                bbox=text.value_box or text.piece,
                pdf_label=text.label or None,
            )
        ],
        reason=_noted(row[parts.state], f"{NOTE_FROM_DISTRICT}: {name}"),
    )


def _rewrite(
    row: dict[str, FieldValue], key: str, text: str, source: FieldValue, note: str
) -> None:
    """Another text in a cell; the evidence and the first reading stay known."""
    old = row[key]
    if old.value == text:
        return
    if old.value:
        note = f"{note}; READ AS: {old.value}"
    row[key] = source.model_copy(
        update={
            "column_key": key,
            "value": text or None,
            "status": FieldStatus.NEEDS_REVIEW,
            "reason": _noted(old if old.value else source, note),
        }
    )


def _split_whole(row: dict[str, FieldValue], parts: AddressParts) -> None:
    """A line that runs on to the PIN code holds the city and state as well.

    They have their own columns. What is left goes to street and area: the street
    ends at a word such as "Road", with a number in brackets behind it.
    """
    key = next((k for k in parts.lines if _PIN.search(row[k].value or "")), None)
    if key is None:
        return
    cell = row[key]
    text = cell.value or ""
    match = list(_PIN.finditer(text))[-1]
    if text[match.end() :].strip(" .,-") or not text[: match.start()].strip(" .,-"):
        return
    text = text[: match.start()].rstrip(" .,-:")
    for name in (row[parts.state].value, row[parts.city].value, row[parts.state].value):
        if name:
            shorter = re.sub(
                rf"(?<!\w){re.escape(name)}\s*$", "", text, flags=re.IGNORECASE
            )
            text = shorter.rstrip(" .,-:") if shorter.strip(" .,-:") else text
    *before, final = text.split() or [""]
    if before and district_named(final, state_of_pin("".join(match.groups()))):
        text = " ".join(before).rstrip(" .,-:")
    after = parts.lines[parts.lines.index(key) + 1 :]
    rest = ""
    if after and not row[after[0]].value and parts.street_words:
        ends = "|".join(re.escape(word) for word in parts.street_words)
        street = re.match(rf".*?\b(?:{ends})\b\.?(?:\s*\([^)]*\))?", text, re.I)
        if street and sum(c.isalpha() for c in text[street.end() :]) >= _FEW_LETTERS:
            text, rest = street[0], text[street.end() :].strip(" .,-")
    if rest:
        _rewrite(row, after[0], rest, cell, NOTE_SPLIT)
    _rewrite(row, key, text, cell, NOTE_SPLIT)


def _district_as_city(
    row: dict[str, FieldValue],
    plan: PlannedRow,
    template: TemplateConfig,
    parts: AddressParts,
) -> None:
    """The district named in this address is the city; the town joins the area."""
    cell, state = row[parts.city], row[parts.state].value
    spec = template.field(parts.city)
    if (
        not parts.city_is_district
        or spec is None
        or not state
        or normalise_place(cell.value or "") in big_cities()
    ):
        return
    known = district_named(cell.value, state) if cell.value else None
    if known is not None:
        if district_named(cell.value or "", None) is None:  # one letter misread
            _rewrite(row, parts.city, known, cell, NOTE_DISTRICT)
        return
    pages = {e.page_index for k in parts.lines for e in row[k].evidence} | {
        e.page_index for e in cell.evidence
    }
    own_block = plan.address_group not in (None, MAIN_ADDRESS_GROUP)
    found = [
        (name, item)
        for item in plan.values.get(parts.city, [])
        if item.page_index in pages
        and not item.doubtful_page
        and (own_block or not is_secondary(item, template, spec))
        and (name := district_named(item.text, state)) is not None
    ]
    if len({name for name, _ in found}) != 1:
        return  # none, or two districts: a person decides
    name, item = max(found, key=lambda pair: pair[1].model_confidence or 0.0)
    source = cell.model_copy(update={"evidence": [_evidence(item)], "reason": None})
    town = cell
    _rewrite(row, parts.city, name, source, NOTE_DISTRICT)
    if town.value and town.evidence:
        _town_to_area(row, town, parts)


def _town_to_area(
    row: dict[str, FieldValue], town: FieldValue, parts: AddressParts
) -> None:
    """Put the town first in the last line, unless a line already names it."""
    text, last = (town.value or "").strip(" .,"), parts.lines[-1]
    name = text.split(",")[0]
    for key in parts.lines[1:-1]:
        if _alike(name, row[key].value or ""):
            return
    pieces = [p.strip() for p in (row[last].value or "").split(",") if p.strip()]
    others = [p for p in pieces if not any(_alike(p, t) for t in text.split(","))]
    _rewrite(row, last, ", ".join([text, *others]), town, NOTE_TOWN)


def _agreed_door(
    row: dict[str, FieldValue],
    plan: PlannedRow,
    parts: AddressParts,
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
) -> None:
    """A door number other places give differently beside the same street.

    Each block of a page is one place. The other number must differ by one
    character and stand in more places than the one in the cell, at least two.
    """
    door, street = row[parts.lines[0]], _compact(row[parts.lines[1]].value)
    own = _compact(door.value)
    head = words((row[parts.lines[1]].value or "").split(",")[0])
    if not own.isdigit() or len(street) < _LONG_STREET:
        return
    places: dict[str, dict[tuple[int, str], Evidence]] = {}
    for first in plan.values.get(parts.lines[0], []):
        for second in plan.values.get(parts.lines[1], []):
            place = (first.page_index, first.section_id or "")
            if (
                place == (second.page_index, second.section_id or "")
                and not first.doubtful_page
                and _compact(second.text) == street
            ):
                places.setdefault(_compact(first.text), {})[place] = _evidence(first)
    for index, texts in pages:  # one line of a bill or statement, often unlabelled
        for item in texts:
            text = _compact(item.value)
            if text.endswith(street) and text != street:
                found = Evidence(
                    region_id=f"text:{index}:{text}",
                    page_index=index,
                    bbox=item.value_box or item.piece,
                    pdf_label=item.label or None,
                )
                place = (index, section_key(item.section))
                places.setdefault(text.removesuffix(street), {})[place] = found
                continue
            # "No 12, 5th cross, ..." anywhere in a longer text.
            number = re.search(
                rf"\b(\d+) {re.escape(head)}\b", words(item.value), re.ASCII
            )
            if number and len(_compact(head)) >= _LONG_STREET:
                found = Evidence(
                    region_id=f"text:{index}:{text}",
                    page_index=index,
                    bbox=item.value_box or item.piece,
                    pdf_label=item.label or None,
                )
                place = (index, section_key(item.section))
                places.setdefault(number[1], {})[place] = found
    ranked = sorted(places, key=lambda n: -len(places[n]))
    best = next((n for n in ranked if n != own and n.isdigit()), None)
    if (
        best is None
        or len(places[best]) < _TWO_PLACES
        or len(places[best]) <= len(places.get(own, {}))
        or edit_distance(best, own) != 1
    ):
        return
    witness = next(iter(places[best].values()))
    source = door.model_copy(update={"evidence": [witness]})
    _rewrite(row, parts.lines[0], best, source, NOTE_DOOR)


def _digits(text: str | None) -> str:
    return re.sub(r"\D", "", text or "")


def _noted(cell: FieldValue, note: str) -> str:
    return "; ".join(filter(None, [note, cell.reason]))


def _fill(
    row: dict[str, FieldValue], key: str, text: str, source: FieldValue, note: str
) -> None:
    old = row[key]
    if old.value:
        note = f"{note}; READ AS: {old.value}"
    row[key] = FieldValue(
        column_key=key,
        value=text,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=source.evidence[:1],
        reason=_noted(old, note) if old.value else note,
    )


def _fit_pin(
    row: dict[str, FieldValue],
    plan: PlannedRow,
    parts: AddressParts,
    state: str | None,
    city: BigCity | None,
) -> None:
    cell = row[parts.pin]
    own = state_of_pin(_digits(cell.value))
    if state is None or (cell.value and own is None and is_pin_area(cell.value)):
        return
    states = known_states()
    if own is not None and states.canonical(own) == state:
        return
    fitting = [
        item
        for item in plan.values.get(parts.pin, [])
        if not item.doubtful_page
        and (found := state_of_pin(_digits(item.text))) is not None
        and states.canonical(found) == state
    ]
    if not fitting:
        if cell.value:
            row[parts.pin] = cell.model_copy(
                update={
                    "status": FieldStatus.NEEDS_REVIEW,
                    "reason": _noted(cell, NOTE_PIN_DOUBT),
                }
            )
        return
    count = Counter(_digits(item.text) for item in fitting)
    best = max(
        fitting,
        key=lambda i: (
            city is not None and _digits(i.text).startswith(city.pin_prefix),
            count[_digits(i.text)],
            i.model_confidence or 0.0,
        ),
    )
    note = NOTE_PIN_FITS + (f"; READ AS: {cell.value}" if cell.value else "")
    row[parts.pin] = FieldValue(
        column_key=parts.pin,
        value=_digits(best.text),
        status=FieldStatus.NEEDS_REVIEW,
        confidence=best.confidence,
        evidence=[_evidence(best)],
        validator_results=best.validator_results,
        reason=_noted(cell, note),
    )


def _fit_std_code(row: dict[str, FieldValue], parts: AddressParts) -> None:
    """A city has one code, so a different one beside a full number is a misreading."""
    number, code = row[parts.landline], row[parts.std_code]
    city = big_cities().get(normalise_place(row[parts.city].value or ""))
    names = [row[parts.city].value or "", city.name if city else ""]
    known = next((c for n in names if (c := std_codes().get(normalise_place(n)))), None)
    if (
        known is None
        or len(_digits(number.value)) != _FULL_NUMBER_DIGITS
        or len(known.lstrip("0")) + _FULL_NUMBER_DIGITS != _WITH_AREA_CODE
        or not all(check.passed for check in number.validator_results)
        or _digits(code.value).lstrip("0") == known.lstrip("0")
    ):
        return
    _fill(row, parts.std_code, known, row[parts.city], NOTE_CITY_CODE)


def _read_twice(left: str, right: str) -> bool:
    a, b = _compact(left), _compact(right)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= _SAME_TEXT


def _door_once(row: dict[str, FieldValue], parts: AddressParts) -> None:
    """Building and street filled alike repeat the house number: once is enough."""
    door, second = (row[key] for key in parts.lines[:2])
    number = (door.value or "").strip(" .,")
    if not number or not number[-1].isdigit() or not second.value:
        return
    again = re.match(rf"{re.escape(number)}[\s,.]+(?=[^\W\d_]{{3}})", second.value)
    if again:
        text = second.value[again.end() :]
        _rewrite(row, parts.lines[1], text, second, NOTE_DOOR_TWICE)


def _finish_lines(
    row: dict[str, FieldValue],
    plan: PlannedRow,
    template: TemplateConfig,
    parts: AddressParts,
) -> None:
    last = parts.lines[-1]
    _door_once(row, parts)
    _area_last(row, parts)
    _landmark_last(row, parts)
    cell = row[last]
    before = ", ".join(row[key].value or "" for key in parts.lines[:-1])
    places = [row[parts.city].value or "", row[parts.state].value or ""]
    if cell.value and (
        _compact(cell.value) in _compact(before)
        or any(_read_twice(cell.value, piece) for piece in before.split(","))
        or any(_compact(cell.value) == _compact(place) for place in places)
    ):
        cell = cell.model_copy(
            update={
                "value": None,
                "status": FieldStatus.NEEDS_REVIEW,
                "reason": _noted(cell, f"{NOTE_REPEAT}: {cell.value}"),
            }
        )
        row[last] = cell
    home = {
        e.page_index
        for key in parts.lines
        for e in row[key].evidence
        if row[key].value and e.page_index is not None
    }
    landmark = _landmark(plan, template, parts, home)
    # Only a line that holds the whole landmark repeats it: "Near X bus stop" says
    # more than the area X.
    if landmark is None or any(
        _read_twice(landmark.text, piece)
        for piece in f"{before}, {cell.value or ''}".split(",")
    ):
        return
    if _compact(landmark.text) in _compact(f"{before} {cell.value or ''}"):
        return
    written = {_compact(piece) for piece in f"{before}, {cell.value or ''}".split(",")}
    if {_compact(piece) for piece in landmark.text.split(",")} - {""} <= written:
        return  # all of it is there, in another order
    text = landmark.text.strip(" .,")
    row[last] = FieldValue(
        column_key=last,
        value=f"{cell.value.rstrip(' ,.')}, {text}" if cell.value else text,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=[*cell.evidence, _evidence(landmark)]
        if cell.value
        else [_evidence(landmark)],
        validator_results=cell.validator_results,
        reason=_noted(cell, NOTE_LANDMARK),
    )


def _area_last(row: dict[str, FieldValue], parts: AddressParts) -> None:
    """ "6th Cross, Lake View" holds the street and, behind it, the area.

    The area has its own line. It moves there when that line is empty and only the
    part before it names a street.
    """
    if len(parts.lines) < 2 or not parts.street_words or row[parts.lines[-1]].value:
        return
    key, last = parts.lines[-2:]
    cell = row[key]
    pieces = [p.strip() for p in (cell.value or "").split(",") if p.strip()]
    if not pieces:
        return
    *street, area = pieces
    names = {word.casefold() for word in parts.street_words}
    if (
        street
        and set(words(street[-1]).split()) & names
        and not set(words(area).split()) & names
        and sum(ch.isalpha() for ch in area) >= _FEW_LETTERS
        and normalise_place(area.strip(" .")) not in big_cities()
    ):
        _rewrite(row, last, area, cell, NOTE_SPLIT)
        _rewrite(row, key, ", ".join(street), cell, NOTE_SPLIT)


def _landmark_last(row: dict[str, FieldValue], parts: AddressParts) -> None:
    """A landmark written between the lines ends the last line.

    It moves only when its line keeps something: "Near the temple" alone may be all
    that an address has for a street.
    """
    if not parts.landmark_words:
        return
    starts = tuple(f"{words(word)} " for word in parts.landmark_words)
    last = parts.lines[-1]
    for key in parts.lines:
        cell = row[key]
        pieces = [p.strip() for p in (cell.value or "").split(",") if p.strip()]
        marks = [p for p in pieces if f"{words(p)} ".startswith(starts)]
        kept = [p for p in pieces if p not in marks]
        if not marks or not kept or (key == last and pieces == [*kept, *marks]):
            continue
        area = kept if key == last else [row[last].value or "", *marks]
        if key == last:
            _rewrite(row, last, ", ".join([*area, *marks]), cell, NOTE_LANDMARK)
            continue
        _rewrite(row, last, ", ".join(filter(None, area)), cell, NOTE_LANDMARK)
        _rewrite(row, key, ", ".join(kept), cell, NOTE_LANDMARK)


def _landmark(
    plan: PlannedRow,
    template: TemplateConfig,
    parts: AddressParts,
    home: set[int],
) -> FieldObservation | None:
    """The best landmark of this address, not a printed list of choices.

    A clear one from the page of the address itself (``home``) comes first. An
    unsure one from there is written when nothing better is read: the
    cell always stays for a person to check. From
    another page, such as a visit report, it has to be clearly read.
    """

    def rank(item: FieldObservation) -> tuple[bool, bool, bool, float]:
        return (
            (item.model_confidence or 0.0) >= _CLEAR,
            item.page_index in home,
            (item.section_id or _UNKNOWN) != _UNKNOWN,
            item.model_confidence or 0.0,
        )

    spec = template.field(parts.lines[-1])
    labels = {_compact(label) for label in parts.landmark_labels}
    own_block = plan.address_group not in (None, MAIN_ADDRESS_GROUP)
    found = [
        item
        for item in plan.values.get(parts.lines[-1], [])
        if spec is not None
        and _compact(item.pdf_label) in labels
        and not item.doubtful_page
        and sum(ch.isalpha() for ch in item.text) >= _LANDMARK_LETTERS
        and " / " not in item.text
        and not item.text.strip()[:1].isdigit()  # an address, not a landmark
        and (item.page_index in home or (item.model_confidence or 0.0) >= _CLEAR)
        and (own_block or not is_secondary(item, template, spec))
    ]
    return max(found, key=rank, default=None)


def _evidence(item: FieldObservation) -> Evidence:
    return Evidence(
        region_id=item.region_id,
        page_index=item.page_index,
        bbox=item.bbox,
        pdf_label=item.pdf_label,
        localization_method=item.localization_method,
        section_id=item.section_id,
    )


def fill_usual_values(
    rows: Sequence[Mapping[str, FieldValue]], template: TemplateConfig
) -> list[Row]:
    """Columns with a usual value (``if_empty``), on rows about a known person."""
    result: list[Row] = []
    for row in rows:
        updated = dict(row)
        for spec in template.scored_fields():
            rule = spec.if_empty
            if rule is None or updated[spec.key].value:
                continue
            if template.only_written and not rule.with_only_written:
                continue
            sources = [updated[k] for k in rule.when_any if updated[k].value]
            special = rule.not_for and any(
                re.search(rule.not_for, s.value or "", re.IGNORECASE) for s in sources
            )
            if sources and not special:
                _fill(updated, spec.key, rule.value, sources[0], NOTE_USUAL)
        result.append(updated)
    return result


NOTE_USUAL = "NOT READ: THE USUAL VALUE FOR A PERSON, PLEASE CHECK"
