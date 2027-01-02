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
from functools import lru_cache
from typing import Any

from PIL import Image
from pydantic import ValidationError

from torus.config.schemas import FieldSpec
from torus.core.errors import ReaderError
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    WORKED_OUT_LABEL,
    BBox,
    FieldLocalization,
    TranscribedText,
    UnmatchedText,
    ValidationContext,
)
from torus.core.types import FieldType
from torus.validate.registry import run_validators

LABEL_SIMILARITY_MIN = 0.88
OFF_ROUTE = "label_matched_on_unexpected_page_type"
_MAX_ITEMS = 60
# No answer: the model's own "null", and date hints printed inside empty boxes.
_EMPTY = frozenset({"", "null", "ddmmyyyy", "ddmmyy"})
_BRACKETS = re.compile(r"\([^)]*\)")
_NOT_WORD = re.compile(r"[\W_]+")
_DIGITS = re.compile(r"\d+")
# The number of a question ("12. * Gender", "(4) Name") is not part of its label.
_QUESTION_NUMBER = re.compile(r"^\s*(?:\(\d{1,3}\)|\d{1,3}\s*[.)])[\s*]*(?=[^\W\d_])")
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
    confidence: float | None = None
    asked_field: str | None = None  # set when the model was asked for this field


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
                "Copy the heading's printed words, not only its number; never name a "
                "section yourself. When a new heading starts, use it for every "
                "answer below it. "
                "One printed row often holds several labels side by side: follow it "
                "to the right edge and return each one. An address block can have a "
                "Landmark beside its last line: always return it, with its own label. "
                "Return every address block on the page, such as the current home, the "
                "parents' home and the office, even when two say the same. "
                "Handwriting in comb boxes has one character per box: join the "
                "characters into one string, with a space where a box is left "
                "empty between words; the box lines are not characters. For tick "
                "boxes, return the text printed beside the ticked box, without the "
                "tick mark. "
                "Never expand, shorten, correct, translate or reformat: "
                "if the page says Rd return Rd, not Road; keep dates, spelling and "
                "punctuation as written. Copy an e-mail address character by "
                "character: write a dot, hyphen or underscore only where one is "
                "visibly written, and a space where there is only a gap; never "
                "complete it from a name or a usual pattern. If NA is written, return "
                "it as written. Use "
                "null only when nothing is written. Copy only what is visible; never "
                "guess, complete or invent. An empty page, a sketch or a photo has no "
                "form: return no answers for it. Skip rows cut off by "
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
    return parse_answers(text)[0]


_FREE_TEXT = frozenset({FieldType.TEXT, FieldType.ADDRESS, FieldType.NAME})

_VALUE = re.compile(r'"value"\s*:\s*(null|"(?:[^"\\]|\\.)*")')


def value_confidences(
    text: str, tokens: Sequence[tuple[str, float]]
) -> list[float | None]:
    """For each answer in the reply, how sure the model was of its weakest part.

    One misread digit is one unsure token, which an average would hide. Empty when
    the tokens do not spell the reply: a score is never guessed.
    """
    if not tokens or not "".join(token for token, _ in tokens).startswith(text):
        return []
    spans: list[tuple[int, int, float]] = []
    start = 0
    for token, score in tokens:
        spans.append((start, start + len(token), score))
        start += len(token)
    found: list[float | None] = []
    for match in _VALUE.finditer(text):
        if match.group(1) == "null":
            found.append(None)
            continue
        first, last = match.span(1)
        written = [
            score
            for a, b, score in spans
            if any(ch.isalnum() for ch in text[max(a, first) : min(b, last)])
        ]
        found.append(min(written) if written else None)
    return found


def parse_answers(
    text: str, tokens: Sequence[tuple[str, float]] = ()
) -> tuple[list[TranscribedItem], list[TranscribedItem]]:
    """Answers, and separately the printed labels with nothing written beside them."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReaderError("page transcription was not valid JSON") from exc
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ReaderError("page transcription has an invalid shape")
    found: list[TranscribedItem] = []
    empty: list[TranscribedItem] = []
    scores = value_confidences(text, tokens)
    if len(scores) != len(items):
        scores = [None] * len(items)
    for item, score in zip(items, scores, strict=True):
        if not isinstance(item, dict):
            continue
        section, label, value = (item.get(k) for k in ("section", "label", "value"))
        if not isinstance(label, str) or not isinstance(value, str | None):
            continue
        if value is None or _compact(value) in _EMPTY:
            if label.strip():
                empty.append(
                    TranscribedItem(
                        section=section if isinstance(section, str) else "",
                        label=label.strip(),
                        value="",
                    )
                )
            continue
        # The answer itself is never edited: Excel shows what the model read.
        found.append(
            TranscribedItem(
                section=section if isinstance(section, str) else "",
                label=label.strip(),
                value=value,
                confidence=score,
            )
        )
    return found, empty


_WHEN = frozenset({"date", "time"})


def fields_for_label(label: str, fields: Sequence[FieldSpec]) -> list[FieldSpec]:
    """Fields whose configured label is this printed one (best matches only)."""
    found = match_label(label, fields)[1]
    if _WHEN & set(re.findall(r"[a-z]+", label.casefold())):  # also in brackets
        # "Residence (Date and Time)" in a call log is when, not which number.
        found = [field for field in found if field.type is not FieldType.PHONE_IN]
    return found


def match_label(
    label: str, fields: Sequence[FieldSpec]
) -> tuple[float, list[FieldSpec]]:
    """Similarity of the best configured label (1.0 = same) and its fields."""
    printed = _normalise(_QUESTION_NUMBER.sub("", label))
    if not printed:
        return 0.0, []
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
        return best, []
    return best, [field for score, field in scored if score == best]


def is_blank_answer(value: str) -> bool:
    return _compact(value) in _EMPTY


# "S.B. No." says savings bank; "Account No" alone is often a card or a loan.
_SB_HEADING = re.compile(
    r"\W*s\W?b\W*(?:a\W?/?\W?c|account)?\W*(?:no|number)?\W*$", re.I
)


def fields_for_text(
    text: TranscribedText | TranscribedItem, fields: Sequence[FieldSpec]
) -> list[FieldSpec]:
    """The field the model chose if it can hold the answer, else those of its label."""
    chosen = [
        field
        for field in fields
        if field.key == text.asked_field and _can_hold(field, text)
    ]
    if chosen or text.label == WORKED_OUT_LABEL:
        return chosen
    label = _normalise(text.label)
    if text.asked_field is not None and label:
        # A label that never marks the field does not do so by its wording either.
        fields = [
            field
            for field in fields
            if field.key != text.asked_field
            or label not in {_normalise(known) for known in field.ask_not_labels}
        ]
    return fields_for_item(text.label, text.value, fields)


def _can_hold(field: FieldSpec, text: TranscribedText | TranscribedItem) -> bool:
    """The model may name a field too easily, so its choice has to pass the checks."""
    if text.label == WORKED_OUT_LABEL:
        return text.value in field.may_suggest
    label = _normalise(text.label)
    if (
        not label
        and field.type is FieldType.ACCOUNT
        and _SB_HEADING.match(text.section)
    ):
        label = _normalise(text.section)  # the printed label was given as the heading
    value = _pin_or_text(field, text.value)
    if (
        value is None
        or not _is_a_choice(field, value)
        or value.rstrip().endswith(":")  # a printed label
        or (label and _normalise(value) == label and not _is_number(value))
        or label in {_normalise(known) for known in field.ask_not_labels}
        or not _label_says(field, label)
    ):
        return False
    context = ValidationContext(column_key=field.key)
    return all(r.passed for r in run_validators(field.validators, value, context))


def _label_says(field: FieldSpec, label: str) -> bool:
    """The label names the field, where the template asks for that."""
    return not field.ask_label_words or any(
        _normalise(word) in label.split() for word in field.ask_label_words
    )


def _is_a_choice(field: FieldSpec, value: str) -> bool:
    """A column with fixed choices takes nothing that names none of them."""
    if field.type is not FieldType.ENUM or field.value_pattern is None:
        return True
    return re.search(rf"\b(?:{field.value_pattern})\b", value.upper()) is not None


def _is_number(value: str) -> bool:
    """Mostly digits: no printed label, even if the model gave it as its own."""
    text = _compact(value)
    return 2 * sum(ch.isdigit() for ch in text) > len(text)


def _is_read(field: FieldSpec) -> bool:
    return (
        not field.passthrough and field.duplicate_of is None and field.derived is None
    )


def fields_for_item(
    label: str, value: str, fields: Sequence[FieldSpec]
) -> list[FieldSpec]:
    """Fields for this answer: by printed label, else by an unmistakable shape."""
    by_label = fields_for_label(label, fields)
    if by_label and all(f.type is FieldType.EMAIL for f in by_label):
        # A mobile number written on the e-mail line is no e-mail address.
        by_label, label = (by_label, label) if "@" in value else ([], "")
    shape = re.sub(r"[\s.\-]", "", value).upper()
    if by_label:
        # An ID number beside "Door No" is still that ID: a shape no other column
        # shares says more than the label of a column that takes any text.
        unmistakable = [
            field
            for field in fields
            if _is_read(field)
            and field.value_pattern is not None
            and field.value_pattern_any_label
            and re.fullmatch(field.value_pattern, shape)
        ]
        # The label of another number wins: a licence number can look like a voter's.
        if unmistakable and all(
            f.type in _FREE_TEXT and not f.needs_digit for f in by_label
        ):
            return unmistakable
        return [f for f in by_label if _pin_or_text(f, value) is not None]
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
    if "indian_state" in field.validators:
        return _STATE_AND_PIN.sub("", value)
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
                and other.asked_field == text.asked_field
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
    whole = [_joined_number(t, fields) for t in drop_cut_answers(carry_sections(texts))]
    for text in _drop_unsplit(whole, fields):
        item = TranscribedItem(
            text.section, text.label, text.value, asked_field=text.asked_field
        )
        found.extend(
            _placed(
                locate_items([item], fields, tile=text.piece, page_index=page_index),
                text,
            )
        )
    return drop_repeats(found)


# Numbers with one fixed pattern: joined parts that fit it are no coincidence.
_FIXED_PATTERNS = frozenset({"driving_licence", "epic", "pan", "passport"})
_STATE_AND_PIN = re.compile(r"(?<=[A-Za-z])[\s,.\-:]*\d{3}\s?\d{3}\W*$")
_NUMBER_START = re.compile(r"[A-Z]{1,5}[\s\-/]*\d{0,4}")


def _joined_number(
    text: TranscribedText, fields: Sequence[FieldSpec]
) -> TranscribedText:
    """A number whose first characters were returned as its label, put together.

    Both parts are as read. Only when no field was named, the value alone does not
    fit, and the two together have exactly the pattern of one field on this page.
    """
    if text.asked_field is not None or not _NUMBER_START.fullmatch(text.label.strip()):
        return text
    joined = f"{text.label.strip()} {text.value.strip()}"

    def fits(field: FieldSpec, value: str) -> bool:
        context = ValidationContext(column_key=field.key)
        return all(r.passed for r in run_validators(field.validators, value, context))

    keys = [
        field.key
        for field in fields
        if _FIXED_PATTERNS & set(field.validators)
        and fits(field, joined)
        and not fits(field, text.value)
    ]
    if len(keys) != 1:
        return text
    return text.model_copy(
        update={"label": "", "value": joined, "asked_field": keys[0]}
    )


def _drop_unsplit(
    texts: Sequence[TranscribedText], fields: Sequence[FieldSpec]
) -> list[TranscribedText]:
    """A whole address named for each of its fields was not split: it is no value.

    It stays for the PIN code, which is taken out of the text. Only answers the model
    named a field for are looked at.
    """
    parts = {f.key for f in fields if f.type is FieldType.ADDRESS}
    whole = {f.key for f in fields if f.type is FieldType.PIN}

    def source(text: TranscribedText) -> tuple[object, ...]:
        return (_corners(text.piece), text.label, text.value)

    named: dict[tuple[object, ...], set[str]] = {}
    for text in texts:
        if text.asked_field is not None:
            named.setdefault(source(text), set()).add(text.asked_field)
    return [
        text
        for text in texts
        if text.asked_field is None
        or text.asked_field in whole
        or len(named[source(text)] & parts) < 2
    ]


def _corners(box: BBox) -> tuple[float, float, float, float]:
    return (box.x0, box.y0, box.x1, box.y1)


def _placed(
    found: Sequence[FieldLocalization], text: TranscribedText
) -> list[FieldLocalization]:
    """Carry over what local OCR knows about this answer."""
    update: dict[str, object] = {
        "second_reader_agrees": text.second_reader_agrees,
        "model_confidence": text.model_confidence,
        "second_look": text.second_look,
    }
    if text.value_box is not None:
        update["value_bbox"] = text.value_box
    return [item.model_copy(update=update) for item in found]


def locate_off_route(
    texts: Sequence[TranscribedText],
    routed: Sequence[FieldSpec],
    others: Sequence[FieldSpec],
    *,
    page_index: int,
) -> list[FieldLocalization]:
    """Answers whose label belongs to a field not expected on this page type.

    The page type may be wrong, so they are kept, marked, for a person to check.
    A bare number is not enough here: it needs its label, or a shape that the
    template calls unmistakable beside any label.
    """
    found: list[FieldLocalization] = []
    for text in drop_cut_answers(carry_sections(texts)):
        if fields_for_text(text, routed) or text.label == WORKED_OUT_LABEL:
            continue
        labelled = bool(_normalise(text.label))
        allowed = [f for f in others if labelled or f.value_pattern_any_label]
        item = TranscribedItem(text.section, text.label, text.value)
        found.extend(
            _placed(
                locate_items([item], allowed, tile=text.piece, page_index=page_index),
                text,
            )
        )
    return [
        item.model_copy(update={"reason": OFF_ROUTE}) for item in drop_repeats(found)
    ]


def unmatched_texts(
    texts: Sequence[TranscribedText], fields: Sequence[FieldSpec], *, page_index: int
) -> list[UnmatchedText]:
    """Each different reading that no column takes."""
    kept: dict[tuple[str, str], UnmatchedText] = {}
    for text in carry_sections(texts):
        if not fields_for_text(text, fields):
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
        for field in fields_for_text(item, fields):
            try:
                found.append(
                    FieldLocalization(
                        field_key=field.key,
                        field_label=item.label or "(no label)",
                        section_id=section_key(item.section),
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
    kept: dict[tuple[str, str, str], FieldLocalization] = {}
    for item in found:
        signature = (item.field_key, item.section_id, _compact(item.value))
        first = kept.setdefault(signature, item)
        # The same answer in two pieces: keep the better evidence for it.
        update: dict[str, object] = {}
        if (item.model_confidence or 0.0) > (first.model_confidence or 0.0):
            update["model_confidence"] = item.model_confidence
        if first.second_look is None and item.second_look is not None:
            update["second_look"] = item.second_look
        if item.second_reader_agrees and not first.second_reader_agrees:
            update["second_reader_agrees"] = True
            update["value_bbox"] = item.value_bbox
        if update:
            kept[signature] = first.model_copy(update=update)
    return list(kept.values())


def _normalise(label: str) -> str:
    return _NOT_WORD.sub(" ", _BRACKETS.sub(" ", label).casefold()).strip()


def _compact(value: str) -> str:
    return _NOT_WORD.sub("", value.casefold())


def compact_text(value: str) -> str:
    """Letters and digits only: spacing and punctuation do not make a difference."""
    return _compact(value)


def section_key(section: str) -> str:
    """A printed heading as a safe id, or ``unknown``."""
    key = _NOT_WORD.sub("_", section.casefold()).strip("_")
    key = re.sub(r"[^a-z0-9_]", "", key)[:48]
    return key if key not in _NO_SECTION else "unknown"


@lru_cache(maxsize=200_000)  # the same few labels are compared on every page
def _similarity(left: str, right: str) -> float:
    # "Address 1" and "Address 2" look alike but are different questions.
    if _DIGITS.findall(left) != _DIGITS.findall(right):
        return 0.0
    return SequenceMatcher(None, left, right).ratio()
