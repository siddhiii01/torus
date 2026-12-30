"""Which readings can be an answer at all, judged without knowing any document.

Nothing is deleted here: the mapper keeps set-aside readings in the review note.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from torus.config.schemas import FieldSpec
from torus.core.types import Charset, FieldType

if TYPE_CHECKING:  # rows.py uses the helpers of this module
    from torus.mapping.rows import FieldObservation

NOT_APPLICABLE = frozenset({"na", "n a", "nil"})
_CHOICES = frozenset({"yes", "no", "y", "n"})
_CHOICE_SPLIT = re.compile(r"[/|]")
_MIN_PHONE_DIGITS = 6  # shortest subscriber number in use
_MIN_DATE_DIGITS = 3  # "1 Jan 71"
_FILLER_LABELS = 3
_ID_TYPES = frozenset(
    {
        FieldType.PIN,
        FieldType.PAN,
        FieldType.AADHAAR,
        FieldType.EPIC,
        FieldType.ACCOUNT,
        FieldType.IFSC,
        FieldType.AMOUNT,
    }
)


def words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def is_unticked_choice(text: str) -> bool:
    """``YES / NO``: every printed option, so nobody chose one."""
    options = [words(part) for part in _CHOICE_SPLIT.split(text)]
    return len(set(options)) >= 2 and set(options) <= _CHOICES


def is_written_remark(text: str) -> bool:
    """Plain words where a number belongs ("APPLIED FOR"): a person should see them."""
    parts = words(text).split()
    return len(parts) >= 2 and all(len(p) >= 3 and p.isalpha() for p in parts)


def fits_field(spec: FieldSpec, text: str) -> bool:
    """Loose shape check: could this be such a value, even if badly read?

    Far weaker than a validator on purpose. A damaged date or an ID in an old
    format still fits; plain words in a date or phone column do not.
    """
    digits = sum(ch.isdigit() for ch in text)
    if digits < spec.min_digits:
        return False
    if spec.type is FieldType.PHONE_IN:
        return digits >= _MIN_PHONE_DIGITS
    if spec.type is FieldType.DATE:
        return digits >= _MIN_DATE_DIGITS
    if spec.type is FieldType.EMAIL:
        return "@" in text
    if spec.type is FieldType.NAME:
        return sum(ch.isalpha() for ch in text) >= 2
    if spec.type in _ID_TYPES or spec.charset is Charset.DIGITS or spec.needs_digit:
        return digits > 0
    return True


def filler_texts(
    found: Iterable[tuple[FieldSpec, FieldObservation]],
) -> set[tuple[int, str]]:
    """``(page, text)`` pairs that are a table's own wording, not answers.

    A checklist can print the same word beside every field name. The sign is one
    text under three or more different labels of a page, at least one of which it
    cannot answer (a word given as a date). Both signs are required: a person's
    name or city may honestly repeat.
    """
    labels: dict[tuple[int, str], set[str]] = {}
    misfit: set[tuple[int, str]] = set()
    for spec, item in found:
        text = words(item.text)
        if not text or text in NOT_APPLICABLE:
            continue
        place = (item.page_index, text)
        labels.setdefault(place, set()).add(words(item.pdf_label or ""))
        if not fits_field(spec, item.text):
            misfit.add(place)
    return {p for p in misfit if len(labels[p]) >= _FILLER_LABELS}


def edit_distance(left: str, right: str) -> int:
    """Fewest single-character changes that turn one text into the other."""
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        previous, row[0] = row[0], i
        for j, b in enumerate(right, start=1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (a != b)),
            )
    return row[-1]


# Two readings this close are one value read twice, not two different answers.
_MAX_SPELLING_CHANGES = 2
_MAX_SPELLING_SHARE = 0.2


def same_but_misread(left: str, right: str) -> bool:
    changes = edit_distance(left, right)
    return changes <= min(
        _MAX_SPELLING_CHANGES, _MAX_SPELLING_SHARE * max(len(left), len(right))
    )
