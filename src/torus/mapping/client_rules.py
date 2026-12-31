"""The client's own rules for a finished row (``client_rules`` in the template).

They run last, so every value they set stays ``needs_review``. The note of the cell
says which rule set it and what was read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from torus.config.schemas import BusinessWords, ClientRules, TemplateConfig
from torus.core.models import WORKED_OUT_LABEL, FieldValue
from torus.core.protocols import Row
from torus.mapping.addresses import NOTE_USUAL, fill_cell
from torus.mapping.answers import edit_distance, same_but_misread, words
from torus.validate.lookup import big_cities, districts_of, normalise_place

NOTE_INITIAL = "THE INITIAL COMES FIRST"
NOTE_NUMBER = "WITH THE WORD FOR A HOUSE NUMBER"
NOTE_CITY = "THE KNOWN NAME OF THIS CITY"
NOTE_INDUSTRY = "NOT READ: WORKED OUT FROM THE BUSINESS"
NOTE_CATEGORY = "NOT READ: WORKED OUT FROM THE INDUSTRY"

_INITIAL_LAST = re.compile(r"([^\W\d_]{2,}) ([^\W\d_])\.?")
# "5th Main" is a street, not a house number.
_HOUSE_NUMBER = re.compile(r"\d+(?!\d|\s*(?:st|nd|rd|th))", re.IGNORECASE)
_LONG_NAME = 5  # one letter of a shorter name is too much of it


def apply_client_rules(
    rows: Sequence[Mapping[str, FieldValue]], template: TemplateConfig
) -> list[Row]:
    result = [dict(row) for row in rows]
    rules = template.client_rules
    if rules is None or template.only_written:
        return result
    for row in result:
        _initial_first(row, template)
        _usual_value(row, template, rules)
        _address(row, template, rules)
        _business(row, rules)
    return result


def _initial_first(row: Row, template: TemplateConfig) -> None:
    for key in template.same_person_names:
        if match := _INITIAL_LAST.fullmatch((row[key].value or "").strip()):
            fill_cell(row, key, f"{match[2]} {match[1]}", row[key], NOTE_INITIAL)


def _usual_value(row: Row, template: TemplateConfig, rules: ClientRules) -> None:
    names = {words(row[k].value or "") for k in template.same_person_names} - {""}
    if len(names) > 1 and not same_but_misread(*sorted(names)):
        return  # a firm and its owner
    for key in rules.usual_value_wins:
        spec = template.field(key)
        usual = spec.if_empty if spec is not None else None
        if usual is None or row[key].value in (None, "", usual.value):
            continue  # an empty cell has had its usual value already
        if source := next((row[k] for k in usual.when_any if row[k].value), None):
            fill_cell(row, key, usual.value, source, NOTE_USUAL)


def _address(row: Row, template: TemplateConfig, rules: ClientRules) -> None:
    parts = template.address_parts
    if parts is None:
        return
    first, city = row[parts.lines[0]], row[parts.city]
    if rules.number_prefix and _HOUSE_NUMBER.match(first.value or ""):
        text = f"{rules.number_prefix}{first.value}"
        fill_cell(row, parts.lines[0], text, first, NOTE_NUMBER)
    if known := _known_city(city.value or "", row[parts.state].value):
        fill_cell(row, parts.city, known, city, NOTE_CITY)


def _known_city(text: str, state: str | None) -> str | None:
    """The city that a short form or a one-letter misreading stands for."""
    said, cities = normalise_place(text), big_cities()
    if said in cities:
        name = cities[said].name
        short = said[0] == name[0].casefold() and len(said) < len(name)
        return name if short else None  # another name of the city stays
    names = {word: city.name for word, city in cities.items()}
    names |= {normalise_place(district): district for district in districts_of(state)}
    if said in names:
        return None
    near = {
        name
        for word, name in names.items()
        if len(word) >= _LONG_NAME and edit_distance(said, word) == 1
    }
    return near.pop() if len(near) == 1 else None


def _business(row: Row, rules: ClientRules) -> None:
    business, industry = row[rules.business_type], row[rules.industry_type]
    suggested = any(e.pdf_label == WORKED_OUT_LABEL for e in industry.evidence)
    # What the form says about the industry counts first, the model's own idea last.
    for source in (business, industry) if suggested else (industry, business):
        entry = _entry(source.value or "", rules)
        if entry is None:
            continue
        if entry.industry != industry.value:
            fill_cell(row, rules.industry_type, entry.industry, source, NOTE_INDUSTRY)
        if not row[rules.category].value:
            fill_cell(row, rules.category, entry.category, source, NOTE_CATEGORY)
        return


def _entry(text: str, rules: ClientRules) -> BusinessWords | None:
    said = text.casefold()
    return next(
        (e for e in rules.business_words if any(word in said for word in e.words)),
        None,
    )
