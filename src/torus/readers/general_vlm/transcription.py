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
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    FieldLocalization,
    TranscribedText,
    UnmatchedText,
)
from torus.core.types import FieldType

LABEL_SIMILARITY_MIN = 0.88
_MAX_ITEMS = 60
# No answer: the model's own "null", and date hints printed inside empty boxes.
_EMPTY = frozenset({"", "null", "ddmmyyyy", "ddmmyy"})
_BRACKETS = re.compile(r"\([^)]*\)")
_NOT_WORD = re.compile(r"[\W_]+")
_DIGITS = re.compile(r"\d+")
_NO_SECTION = frozenset({"", "null", "none", "unknown", "empty"})
_WORD = re.compile(r"[^\W\d_]{3,}")
_PIN_IN_TEXT = re.compile(r"(?<!\d)[1-9]\d{2} ?\d{3}(?!\d)")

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


_CUT_MIN = 4  # shorter answers may be complete by chance


def split_box(
    box: BBox, page_size: tuple[int, int], *, rows_only: bool = False
) -> list[BBox]:
    """Two overlapping halves of a piece, cut across its longer side."""
    parts = _spans(2, 0.2)
    width, height = box.x1 - box.x0, box.y1 - box.y0
    if not rows_only and width * page_size[0] > height * page_size[1]:
        return [
            BBox(x0=box.x0 + a * width, y0=box.y0, x1=box.x0 + b * width, y1=box.y1)
            for a, b in parts
        ]
    return [
        BBox(x0=box.x0, y0=box.y0 + a * height, x1=box.x1, y1=box.y0 + b * height)
        for a, b in parts
    ]


def side_boxes(strip: BBox) -> list[BBox]:
    """Left and right part of a strip; the overlap keeps middle answers whole."""
    width = strip.x1 - strip.x0
    return [
        BBox(x0=strip.x0 + a * width, y0=strip.y0, x1=strip.x0 + b * width, y1=strip.y1)
        for a, b in _spans(2, 0.2)
    ]


def pad_square(image: Image.Image) -> Image.Image:
    """White margin up to a square: models squeeze any other shape."""
    side = max(image.size)
    if image.width == image.height:
        return image
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


_CLOSE_UP_NOTE = (
    " There are three images of the same part: first the whole width, then "
    "close-ups of its left and right side, which overlap. Take labels and section "
    "headings from the first image, check every character in the close-ups, and "
    "list each answer once."
)


def build_transcription_messages(*, close_ups: bool = False) -> list[dict[str, str]]:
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
                "punctuation as written. Copy an e-mail address character by "
                "character: write a dot, hyphen or underscore only where one is "
                "visibly written, and a space where there is only a gap; never "
                "complete it from a name or a usual pattern. If NA is written, return "
                "it as written. Use "
                "null only when nothing is written. Copy only what is visible; never "
                "guess, complete or invent. Skip rows cut off by "
                "the image edge. Also return, with an empty label, the printed "
                "heading of an identity card, an identity number printed without a "
                "label, and any handwritten number or note that has no printed "
                "label. Return JSON only." + (_CLOSE_UP_NOTE if close_ups else "")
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
    """Validate the reply; rows without an answer are dropped.

    An empty label is kept: the text has nothing printed beside it.
    """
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
        if _compact(value) not in _EMPTY:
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
        if _is_read(field)
    ]
    best = max((score for score, _ in scored), default=0.0)
    if best < LABEL_SIMILARITY_MIN:
        return []
    return [field for score, field in scored if score == best]


def _is_read(field: FieldSpec) -> bool:
    return (
        not field.passthrough and field.duplicate_of is None and field.derived is None
    )


def fields_for_item(
    label: str, value: str, fields: Sequence[FieldSpec]
) -> list[FieldSpec]:
    """Fields for this answer: by printed label, else by an unmistakable shape."""
    by_label = fields_for_label(label, fields)
    if by_label:
        return [f for f in by_label if _pin_or_text(f, value) is not None]
    shape = re.sub(r"[\s.\-]", "", value).upper()
    return [
        field
        for field in fields
        if _is_read(field)
        and field.value_pattern is not None
        and (field.value_pattern_any_label or not _normalise(label))
        and re.fullmatch(field.value_pattern, shape)
    ]


def _pin_or_text(field: FieldSpec, value: str) -> str | None:
    """A PIN column takes the PIN out of a whole address, or nothing from it.

    An email address has no spaces, however widely it was written.
    """
    if field.type is FieldType.EMAIL and "@" in value:
        return "".join(value.split())
    if field.type is not FieldType.PIN or not _WORD.search(value):
        return value
    pins = set(_PIN_IN_TEXT.findall(value))
    return pins.pop() if len(pins) == 1 else None


def carry_sections(texts: Sequence[TranscribedText]) -> list[TranscribedText]:
    """Give an answer below a cut its section heading, when the overlap proves it.

    Pieces overlap, so an answer near a cut is read twice: once with its heading
    and once without. That repeat names the section for it and for the answers
    after it, up to the next heading. Nothing is assumed without such a repeat.
    """
    pieces: dict[tuple[float, float, float, float], list[TranscribedText]] = {}
    for text in texts:
        box = text.piece
        pieces.setdefault((box.x0, box.y0, box.x1, box.y1), []).append(text)
    known: dict[tuple[str, str], set[str]] = {}
    result: list[TranscribedText] = []
    for members in pieces.values():
        current = ""
        fixed: list[TranscribedText] = []
        for text in members:
            if _compact(text.section) not in _NO_SECTION:
                current = ""
            else:
                repeated = known.get((_normalise(text.label), _compact(text.value)))
                if repeated is not None:
                    current = next(iter(repeated)) if len(repeated) == 1 else ""
                text = text.model_copy(update={"section": current})
            fixed.append(text)
        for text in fixed:
            if text.section and _normalise(text.label):
                key = (_normalise(text.label), _compact(text.value))
                known.setdefault(key, set()).add(text.section)
        result.extend(fixed)
    return result


def drop_cut_answers(texts: Sequence[TranscribedText]) -> list[TranscribedText]:
    """Of a row read in two overlapping pieces, keep the answer that was whole.

    Only when the same label has, in the other piece, an answer that starts or
    ends with this one: that one lost its end at the cut.
    """

    def cut_short(text: TranscribedText) -> bool:
        short, label = _compact(text.value), _normalise(text.label)
        return (
            len(short) >= _CUT_MIN
            and bool(label)
            and any(
                other.piece != text.piece
                and other.piece.y0 < text.piece.y1
                and text.piece.y0 < other.piece.y1
                and other.piece.x0 < text.piece.x1
                and text.piece.x0 < other.piece.x1
                and (
                    not other.section
                    or not text.section
                    or _compact(other.section) == _compact(text.section)
                )
                and _normalise(other.label) == label
                and len(whole := _compact(other.value)) > len(short)
                and (whole.startswith(short) or whole.endswith(short))
                for other in texts
            )
        )

    return [text for text in texts if not cut_short(text)]


def locate_texts(
    texts: Sequence[TranscribedText], fields: Sequence[FieldSpec], *, page_index: int
) -> list[FieldLocalization]:
    """Field values of one page from everything read on it (no model needed)."""
    found: list[FieldLocalization] = []
    for text in drop_cut_answers(carry_sections(texts)):
        item = TranscribedItem(text.section, text.label, text.value)
        found.extend(
            locate_items([item], fields, tile=text.piece, page_index=page_index)
        )
    return drop_repeats(found)


def unmatched_texts(
    texts: Sequence[TranscribedText], fields: Sequence[FieldSpec], *, page_index: int
) -> list[UnmatchedText]:
    """Each different reading that no column takes."""
    kept: dict[tuple[str, str], UnmatchedText] = {}
    for text in carry_sections(texts):
        if not fields_for_item(text.label, text.value, fields):
            kept.setdefault(
                (_normalise(text.label), _compact(text.value)),
                UnmatchedText(
                    page_index=page_index,
                    section=text.section,
                    label=text.label,
                    value=text.value,
                ),
            )
    return list(kept.values())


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
        for field in fields_for_item(item.label, item.value, fields):
            section = _NOT_WORD.sub("_", item.section.casefold()).strip("_")
            section = re.sub(r"[^a-z0-9_]", "", section)[:48]
            try:
                found.append(
                    FieldLocalization(
                        field_key=field.key,
                        field_label=item.label or "(no label)",
                        section_id=section if section not in _NO_SECTION else "unknown",
                        page_index=page_index,
                        label_bbox=tile,
                        value_bbox=tile,
                        value=_pin_or_text(field, item.value) or item.value,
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
