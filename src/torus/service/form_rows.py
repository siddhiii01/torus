"""The printed rows "Address 1", "Address 2", "Address 3" of a form, each in its line.

The mapping puts a door number in line 1 and the street in line 2. That suits an
address written as one text, but on a form with its own rows it moves every row one
line down. Here each row goes back to its line; the words stay those already chosen.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import AddressParts
from torus.core.models import FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.readers.general_vlm.transcription import compact_text

_ROW = re.compile(r"\W*address\W*(?:line)?\W*([123])\W*", re.IGNORECASE)
_SAME = 0.7
NOTE = "EACH ROW OF THE FORM IN ITS OWN LINE"


def rows_of_the_form(
    rows: Sequence[Row],
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    parts: AddressParts,
) -> list[Row]:
    return [_laid_out(dict(row), pages, parts) for row in rows]


def _alike(left: str, right: str) -> float:
    return SequenceMatcher(None, compact_text(left), compact_text(right)).ratio()


def _laid_out(
    row: dict[str, FieldValue],
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    parts: AddressParts,
) -> Row:
    one, two, three = parts.lines[:3]
    if any(k not in row for k in (one, two, three)):
        return row
    door, street = row[one].value or "", row[two].value or ""
    if not door or not street:
        return row
    boxes = _boxes(row[one], door, street, pages)
    if boxes is None:
        return row
    first, second = boxes
    moved = _rest_of(first, door)
    words = _words(street)
    count = len(_words(moved))
    if not moved or count > len(words) or _alike(_first(words, count), moved) < _SAME:
        return row
    comma = "," if re.search(rf"{re.escape(door[-1])}\W*?,", first) else ""
    whole = f"{door.rstrip(' ,')}{comma} {_first(words, count).strip(' ,')}"
    left = " ".join(words[count:]).strip(" ,")
    third = [p.strip() for p in (row[three].value or "").split(",") if p.strip()]
    result = dict(row)
    _put(result, one, whole, row[one])
    if left:
        _put(result, two, left, row[two])
    elif second and third and _alike(third[0], second) >= _SAME:
        _put(result, two, third[0], row[three])
        _put(result, three, ", ".join(third[1:]) or None, row[three])
    elif not second or _alike(second, moved) < _SAME:
        # The second row is empty, or only the town, which has its own column.
        _put(result, two, None, row[two])
    return result


def _words(text: str) -> list[str]:
    """The words, without a stray mark of the pen that stands alone."""
    spaced = re.sub(r",(?=\w)", ", ", text)
    return [w for w in spaced.split() if re.search(r"\w", w) or w in "&-"]


def _first(words: Sequence[str], count: int) -> str:
    return " ".join(words[:count])


def _rest_of(first: str, door: str) -> str:
    """The words of the first row behind the door number."""
    words = _words(first)
    for count in range(1, len(words)):
        own = compact_text(" ".join(words[:count]))
        if own == compact_text(door) or (
            len(own) == len(compact_text(door)) and _alike(own, door) >= 0.5
        ):
            return " ".join(words[count:]).strip(" ,'")
    return ""


def _boxes(
    cell: FieldValue,
    door: str,
    street: str,
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
) -> tuple[str, str] | None:
    """Rows 1 and 2 of the form section that this address was taken from."""
    shown = {e.page_index for e in cell.evidence}
    best: tuple[float, str, str] | None = None
    for index, texts in pages:
        if index not in shown:
            continue
        sections: dict[str, dict[str, str]] = {}
        for text in texts:
            said = _ROW.fullmatch(text.label)
            if said:
                sections.setdefault(text.section, {}).setdefault(said[1], text.value)
                continue
        for found in sections.values():
            first = found.get("1", "")
            score = _alike(first, f"{door} {street}"[: len(first) + 4])
            score += 0.1 if "2" in found else 0.0  # the fuller of two copies
            if score >= _SAME and (best is None or score > best[0]):
                best = (score, first, found.get("2", ""))
    return None if best is None else best[1:]


def _put(
    row: dict[str, FieldValue], key: str, value: str | None, source: FieldValue
) -> None:
    if value == row[key].value:
        return
    reason = "; ".join(filter(None, [NOTE, source.reason]))
    status = FieldStatus.NEEDS_REVIEW if value else FieldStatus.NOT_FOUND
    row[key] = source.model_copy(
        update={
            "column_key": key,
            "value": value,
            "status": status,
            "reason": reason,
            "evidence": source.evidence if value else [],
        }
    )
