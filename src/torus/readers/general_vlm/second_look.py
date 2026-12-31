"""Read one doubtful answer again: closer pictures, one question, its writing rule.

The first reading copies a whole strip. Here the model is asked about a single
answer. It is never shown the earlier reading: a model shown a value tends to
repeat it, and then agreement proves nothing. The rule only says what kind of
answer belongs there; the prompt forbids changing a character to satisfy it, and
an unreadable character comes back as ``?`` instead of a guess.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from torus.config.schemas import FieldSpec
from torus.core.errors import ReaderError
from torus.core.models import BBox
from torus.readers.general_vlm.transcription import side_boxes, value_confidences

# What such an answer normally looks like, by the check the column already uses.
# Public standards and plain meaning only; nothing here describes a client's form.
READ_RULES: dict[str, str] = {
    "indian_mobile": (
        "an Indian mobile number: digits only, normally 10, the first being 6, 7, 8 "
        "or 9; +91 or 0 may be written before it"
    ),
    "indian_landline": (
        "a landline number: digits only, 6 to 8 of them, or 10 to 11 when the area "
        "code is written with it"
    ),
    "std_code": "a telephone area code: 2 to 4 digits, often with a 0 before them",
    "indian_pin": "an Indian PIN code: digits only, normally 6, the first not 0",
    "date": (
        "a date: normally day, month, year; the day is 1 to 31 and the month 1 to 12 "
        "or a month name; the year may have 2 or 4 digits. In a row of boxes it is "
        "often 8 digits, DDMMYYYY: read each box by itself, also the first digit of "
        "the day and of the month"
    ),
    "pan": (
        "a PAN: normally 10 characters, 5 capital letters, then 4 digits, then 1 "
        "capital letter"
    ),
    "aadhaar": (
        "an Aadhaar number: digits only, normally 12, often in groups of 4; some "
        "digits may be printed as X or *: copy those as X"
    ),
    "epic": (
        "a voter card number: normally 3 capital letters and then 7 digits; older "
        "cards have a longer number with letters, digits and slashes"
    ),
    "driving_licence": (
        "a driving licence number: 2 capital letters for the state, then only digits "
        "(the 2 after the letters are digits too, not H, I or O); "
        "spaces, hyphens or slashes may be written between the parts"
    ),
    "passport": "a passport number: normally 1 capital letter and then 7 digits",
    "ration_card": (
        "a ration card number: 5 to 20 letters and digits; each state has its own "
        "pattern, for example 12/A/1234567 or 3 letters and 12 digits; copy slashes"
    ),
    "cin": "a company number (CIN): normally 21 capital letters and digits",
    "ifsc": (
        "a bank branch code (IFSC): normally 11 characters, 4 capital letters, then "
        "the digit 0, then 6 letters or digits"
    ),
    "account_number": "a bank account number: digits only, normally 9 to 18",
    "email": (
        "an e-mail address: one @ and at least one dot after it, without spaces; "
        "write a dot, hyphen or underscore only where one is visible"
    ),
    "plain_name": (
        "the name of a person or a firm: words made of letters, sometimes initials; "
        "names have many honest spellings, so copy the letters that are there"
    ),
    "gender": (
        "a gender, written or ticked. For tick boxes the tick is the answer: look at "
        "each box separately and return only the text that belongs to the box with a "
        "mark in or across it. Boxes usually stand to the left of their text. With no "
        "marked box found is empty"
    ),
    "indian_state": "the name or short form of an Indian state or union territory",
    "place_name": "the name of a city, town, village or district, in letters",
    "address_text": (
        "part of a postal address: words, house or plot numbers, commas and slashes; "
        "copy only the lines that belong to this label"
    ),
    "interest_rate": (
        "a rate of interest: a number, often with a decimal point and a % sign, or a "
        "base rate plus a number; look carefully for the decimal point"
    ),
    "short_text": "a short written or ticked answer in words",
}
_ANY_ANSWER = "a short answer; nothing more is known about its form"

READ = "answer"
EMPTY = "empty"
NOT_VISIBLE = "not_visible"
UNCLEAR = "unclear"
FAILED = "failed"
UNREADABLE = "?"

SECOND_LOOK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "found": {"type": "string", "enum": [READ, EMPTY, NOT_VISIBLE]},
        "value": {"type": ["string", "null"], "maxLength": 160},
    },
    "required": ["found", "value"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Question:
    """One answer to read again, and which parts of the page to show."""

    label: str
    section: str
    rule: str
    band: BBox  # the row with its surroundings
    close: tuple[BBox, ...]  # nearer pictures of the answer area
    located: bool  # False: only the strip it came from is known
    wanted: str = ""  # what the field holds, when the model named the field
    simple: bool = False  # the short question, for a field the model named


@dataclass(frozen=True)
class SecondAnswer:
    outcome: str
    value: str = ""
    confidence: float | None = None


def rule_for(fields: Sequence[FieldSpec]) -> str:
    """The writing rule for these columns; two kinds of answer give both rules."""
    rules = [
        READ_RULES[name]
        for field in fields
        for name in field.validators
        if name in READ_RULES
    ]
    return ", or ".join(dict.fromkeys(rules)) or _ANY_ANSWER


_SYSTEM = (
    "You read one answer on a scanned form. All images show the same place: the "
    "first is a wider view, the others are close-ups that may cut the answer at an "
    "edge. Parts of other rows may be visible: they are not your answer.\n"
    "Step 1. In the first image find the printed label you are given. Its answer is "
    "beside it, below it, or in the row of boxes after it, and ends where the next "
    "printed label begins. If the label is not there, say not_visible. If no label "
    "is given, find the answer by its description.\n"
    "Step 2. Read only that answer, one character at a time, from left to right, in "
    "the closest image that shows it. Compare with the other images before deciding.\n"
    "Rules:\n"
    "- Copy exactly what is written. Do not correct spelling, complete, shorten, "
    "translate, reformat or change the script.\n"
    "- With one character per box, join the characters; box lines are not "
    "characters. Count the filled boxes: return as many characters.\n"
    "- Decide look-alikes by the pen strokes, not by what is usual: 0 and 6, 1 and "
    "7, 3 and 8, 4 and 9, 5 and 6, 2 and Z, 5 and S, 8 and B, 0 and O, 1 and I, U "
    "and V, M and N.\n"
    "- If characters are crossed out and rewritten, return the rewritten ones.\n"
    "- Stamps, signatures, ticks, dirt and lines crossing the answer are not part "
    "of it.\n"
    f"- Write {UNREADABLE} for each character you cannot read. Never guess one.\n"
    "- The description says what is normally written there. Use it only to find the "
    "answer and to tell a letter from a digit. The paper may be wrong: if it has too "
    "few or too many characters, return them as they are. Never add, drop or change "
    "a character to fit the description.\n"
    "- found is empty only when nothing is written in the answer area; value is then "
    "null.\n"
    "Return JSON only."
)


_SIMPLE = (
    "Read one answer on a scanned page. The first image is the wider view, the others "
    "are close-ups of parts of it.\n"
    "Find the printed label under its heading and copy what is written for it, "
    "character by character. Do not correct, complete or guess. Write "
    f"{UNREADABLE} for a character you cannot read.\n"
    "found is empty if nothing is written there, and not_visible if you cannot find "
    "it. Both are normal results. Return JSON only."
)


def _simple_messages(question: Question) -> list[dict[str, str]]:
    label, heading = question.label.strip(), question.section.strip()
    lines = [
        f"Label: {label}" if label else "",
        f"Heading: {heading}" if heading else "",
        f"What it is: {question.wanted}" if question.wanted else "",
        'Return {"found":"answer|empty|not_visible","value":"... or null"}.',
    ]
    return [
        {"role": "system", "content": _SIMPLE},
        {"role": "user", "content": "\n".join(filter(None, lines))},
    ]


def build_second_look_messages(question: Question) -> list[dict[str, str]]:
    if question.simple:
        return _simple_messages(question)
    label = question.label.strip()
    where = [f'Printed label: "{label}"' if label else "No label is printed beside it."]
    if question.section.strip():
        where.append(f'Section heading above it: "{question.section.strip()}"')
    where.append(f"Description: {question.rule}.")
    if question.wanted:
        where.append(
            "More than one answer can stand at this label, such as the parts of an "
            "address. Return only the part that this field holds:\n" + question.wanted
        )
    where.append('Return {"found":"answer|empty|not_visible","value":"... or null"}.')
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n".join(where)},
    ]


def parse_second_answer(
    text: str, tokens: Sequence[tuple[str, float]] = ()
) -> SecondAnswer:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReaderError("second look was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ReaderError("second look has an invalid shape")
    found, value = payload.get("found"), payload.get("value")
    if found not in (READ, EMPTY, NOT_VISIBLE) or not isinstance(value, str | None):
        raise ReaderError("second look has an invalid shape")
    if found != READ:
        return SecondAnswer(found)
    if value is None or not any(ch.isalnum() for ch in value):
        return SecondAnswer(UNCLEAR)
    if UNREADABLE in value:
        return SecondAnswer(UNCLEAR, value.strip())
    scores = value_confidences(text, tokens)
    return SecondAnswer(READ, value.strip(), scores[0] if len(scores) == 1 else None)


# Shares of the page width and height. A model shrinks every image to one size, so
# a narrower picture shows the same handwriting larger.
_BAND_RIGHT = 0.55
_CLOSE_WIDTH = 0.36
_CLOSE_OVERLAP = 0.04
_MARGIN = 0.01
_MIN_BAND = 0.05
_LINE_MAX = 0.02  # a label box may cover a few rows: the margin is still one line


def pictures(
    label: BBox | None, value: BBox | None, strip: BBox
) -> tuple[BBox, tuple[BBox, ...], bool]:
    """The wider view, the close-ups, and whether the place itself is known."""
    known = [box for box in (label, value) if box is not None]
    if not known:
        return strip, tuple(side_boxes(strip)), False
    height = min(_LINE_MAX, max(box.y1 - box.y0 for box in known))
    top = min(box.y0 for box in known) - 1.5 * height
    # Room for an answer written below its label.
    bottom = max(box.y1 for box in known) + (3.0 if value is None else 1.5) * height
    missing = max(0.0, _MIN_BAND - (bottom - top)) / 2
    top, bottom = max(0.0, top - missing), min(1.0, bottom + missing)

    def across(x0: float, x1: float) -> BBox:
        return BBox(x0=max(0.0, x0), y0=top, x1=min(1.0, x1), y1=bottom)

    left = min(box.x0 for box in known) - _MARGIN
    if value is not None:
        right = max(max(box.x1 for box in known) + 5 * _MARGIN, left + 0.3)
        return across(left, right), (across(value.x0 - 0.02, value.x1 + 0.02),), True
    assert label is not None
    start = min(label.x1 - _MARGIN, 1.0 - _CLOSE_WIDTH / 2)
    close = [across(start, start + _CLOSE_WIDTH)]
    if start + _CLOSE_WIDTH < 1.0 - 2 * _CLOSE_OVERLAP:
        following = start + _CLOSE_WIDTH - _CLOSE_OVERLAP
        close.append(across(following, following + _CLOSE_WIDTH))
    return across(left, label.x1 + _BAND_RIGHT), tuple(close), True
