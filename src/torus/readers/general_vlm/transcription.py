"""Read a form page piece by piece and match printed labels to fields in code.

Many vision models shrink every image to a small fixed size, so a whole page
loses its handwriting. The page is therefore cut into overlapping pieces. The
model only transcribes "label: answer" pairs; it never sees the list of wanted
fields, because a model asked to find a field tends to invent one. Matching a
label to a column is done here, from the template's own label lists.

Evidence for a value is the piece it was read from, not a model-drawn box.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from PIL import Image
from pydantic import ValidationError

from torus.config.schemas import FieldSpec
from torus.core.errors import ReaderError
from torus.core.models import TRANSCRIPTION_METHOD, BBox, FieldLocalization

LABEL_SIMILARITY_MIN = 0.88
_MAX_ITEMS = 60
# No answer: the model's own "null", and date hints printed inside empty boxes.
_EMPTY = frozenset({"", "null", "ddmmyyyy", "ddmmyy"})
_BRACKETS = re.compile(r"\([^)]*\)")
_NOT_WORD = re.compile(r"[\W_]+")
_DIGITS = re.compile(r"\d+")

TRANSCRIPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "maxItems": _MAX_ITEMS,
            "items": {
                "type": "object",
                "properties": {
                    "section": {"type": "string", "maxLength": 48},
                    "label": {"type": "string", "maxLength": 80},
                    "value": {"type": ["string", "null"], "maxLength": 160},
                },
                "required": ["section", "label", "value"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class TranscribedItem:
    """One printed label and its answer, as the model read them."""

    section: str
    label: str
    value: str


def tile_boxes(rows: int, cols: int, overlap: float) -> list[BBox]:
    """Overlapping pieces covering the page, in reading order (page fractions)."""
    return [
        BBox(x0=x0, y0=y0, x1=x1, y1=y1)
        for y0, y1 in _spans(rows, overlap)
        for x0, x1 in _spans(cols, overlap)
    ]


def _spans(count: int, overlap: float) -> list[tuple[float, float]]:
    size = 1.0 / (count - (count - 1) * overlap)
    step = size * (1.0 - overlap)
    return [(i * step, min(1.0, i * step + size)) for i in range(count)]


def crop_tile(page: Image.Image, box: BBox) -> Image.Image:
    return page.crop(
        (
            round(box.x0 * page.width),
            round(box.y0 * page.height),
            round(box.x1 * page.width),
            round(box.y1 * page.height),
        )
    )


def build_transcription_messages() -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You transcribe filled-in forms. The image is one part of a form "
                "page; the edges may cut some rows. Go through it from top to "
                "bottom. For every printed label whose answer area is visible, "
                "return the section heading above it (empty if not visible), the "
                "label exactly as printed, and the answer exactly as written. "
                "Handwriting in comb boxes has one character per box: join the "
                "characters into one string, with a space where a box is left "
                "empty between words; the box lines are not characters. For tick "
                "boxes, return the text printed beside the ticked box, without the "
                "tick mark. Never expand, shorten, correct, translate or reformat: "
                "if the page says M return M, not Male; keep dates, spelling and "
                "punctuation as written. If NA is written, return it as written. Use "
                "null only when nothing is written. Copy only what is visible; never "
                "guess, complete or invent. Skip rows cut off by "
                "the image edge. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                'Return {"items":[{"section":"...","label":"...",'
                '"value":"... or null"}]}.'
            ),
        },
    ]


def parse_transcription(text: str) -> list[TranscribedItem]:
    """Validate the reply; rows without an answer are dropped."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReaderError("page transcription was not valid JSON") from exc
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ReaderError("page transcription has an invalid shape")
    found: list[TranscribedItem] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        section, label, value = (item.get(k) for k in ("section", "label", "value"))
        if not isinstance(label, str) or not isinstance(value, str):
            continue
        # The answer itself is never edited: Excel shows what the model read.
        if label.strip() and _compact(value) not in _EMPTY:
            found.append(
                TranscribedItem(
                    section=section if isinstance(section, str) else "",
                    label=label.strip(),
                    value=value,
                )
            )
    return found


def fields_for_label(label: str, fields: Sequence[FieldSpec]) -> list[FieldSpec]:
    """Fields whose configured label is this printed one (best matches only)."""
    printed = _normalise(label)
    if not printed:
        return []
    scored = [
        (
            max(
                _similarity(printed, _normalise(known))
                for known in (field.excel_header, *field.synonyms)
            ),
            field,
        )
        for field in fields
        if not field.passthrough and field.duplicate_of is None
    ]
    best = max((score for score, _ in scored), default=0.0)
    if best < LABEL_SIMILARITY_MIN:
        return []
    return [field for score, field in scored if score == best]


def locate_items(
    items: Sequence[TranscribedItem],
    fields: Sequence[FieldSpec],
    *,
    tile: BBox,
    page_index: int,
) -> list[FieldLocalization]:
    """Turn transcribed pairs into field values located at their page piece."""
    found: list[FieldLocalization] = []
    for item in items:
        for field in fields_for_label(item.label, fields):
            section = _NOT_WORD.sub("_", item.section.casefold()).strip("_")
            section = re.sub(r"[^a-z0-9_]", "", section)[:48]
            try:
                found.append(
                    FieldLocalization(
                        field_key=field.key,
                        field_label=item.label,
                        section_id=section or "unknown",
                        page_index=page_index,
                        label_bbox=tile,
                        value_bbox=tile,
                        value=item.value,
                        method=TRANSCRIPTION_METHOD,
                        reason="label_matched_in_transcription",
                    )
                )
            except ValidationError as exc:
                raise ReaderError("page transcription item is invalid") from exc
    return found


def drop_repeats(found: Sequence[FieldLocalization]) -> list[FieldLocalization]:
    """Keep a value once per section (pieces overlap on purpose).

    The same answer in two sections is two facts: applicant and spouse can match.
    """
    kept: list[FieldLocalization] = []
    seen: set[tuple[str, str, str]] = set()
    for item in found:
        signature = (item.field_key, item.section_id, _compact(item.value))
        if signature not in seen:
            seen.add(signature)
            kept.append(item)
    return kept


def _normalise(label: str) -> str:
    return _NOT_WORD.sub(" ", _BRACKETS.sub(" ", label).casefold()).strip()


def _compact(value: str) -> str:
    return _NOT_WORD.sub("", value.casefold())


def _similarity(left: str, right: str) -> float:
    # "Address 1" and "Address 2" look alike but are different questions.
    if _DIGITS.findall(left) != _DIGITS.findall(right):
        return 0.0
    return SequenceMatcher(None, left, right).ratio()
