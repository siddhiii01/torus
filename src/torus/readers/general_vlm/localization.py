"""Local-VLM field-box proposals and optional OCR/layout candidate selection."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, OrderedDict
from collections.abc import Sequence
from typing import Any, Protocol

from PIL import Image, ImageDraw
from pydantic import ValidationError

from torus.config.schemas import FieldSpec
from torus.core.crop import CropSpec
from torus.core.errors import ReaderError
from torus.core.models import (
    BBox,
    FieldLocalization,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
)
from torus.logging import get_logger
from torus.readers.document_vlm.local_client import VlmCompletion
from torus.readers.general_vlm.client import Completion

_PROMPT_VERSION = "field-candidate-selection-v1"
_PAGE_PROMPT_VERSION = "gemma-page-box-localization-v3"
_CACHE_LIMIT = 64
# One form label rarely repeats in more than three sections (for example
# residence, permanent and office addresses).
_MAX_SECTIONS_PER_FIELD = 3
_MAX_LABEL_CHARS = 80
_MAX_VALUE_CHARS = 160
# Page boxes are requested as whole numbers on a 0-1000 grid.
_BOX_SCALE = 1000
log = get_logger(__name__)


class StructuredVlmClient(Protocol):
    def complete_structured(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        image: Image.Image | None,
        schema: dict[str, Any],
    ) -> Completion | VlmCompletion: ...


def build_localization_messages(
    candidates: Sequence[FieldLocalizationCandidate],
) -> list[dict[str, str]]:
    """Ask the model to select existing candidate IDs, never invent boxes."""
    candidate_data = [
        {
            "mark": index,
            "candidate_id": candidate.candidate_id,
            "field_key": candidate.field_key,
            "field_label": candidate.field_label,
        }
        for index, candidate in enumerate(candidates, start=1)
    ]
    return [
        {
            "role": "system",
            "content": (
                "You verify field candidates in a form image. Use only the "
                "provided candidate IDs. Never invent coordinates or transcribe "
                "values. Select every candidate whose visible label-to-value "
                "relationship is clear. Leave ambiguous or absent fields "
                "unselected. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Numbered overlays mark precomputed label and value candidates. "
                "The mapping from overlay number to candidate ID and configured "
                "field is:\n"
                + json.dumps(
                    candidate_data,
                    ensure_ascii=True,
                    separators=(",", ":"),
                )
                + '\nReturn exactly {"selected_candidate_ids":["candidate_id"]}. '
                "Return an empty list when none is unambiguous."
            ),
        },
    ]


def localization_schema(
    candidates: Sequence[FieldLocalizationCandidate],
) -> dict[str, Any]:
    """Build the constrained JSON schema for this page's candidate IDs."""
    ids = list(dict.fromkeys(candidate.candidate_id for candidate in candidates))
    return {
        "type": "object",
        "properties": {
            "selected_candidate_ids": {
                "type": "array",
                "items": {"type": "string", "enum": ids},
            }
        },
        "required": ["selected_candidate_ids"],
        "additionalProperties": False,
    }


def build_page_localization_messages(
    fields: Sequence[FieldSpec],
) -> list[dict[str, str]]:
    """Ask the local VLM to locate configured fields directly on the page."""
    field_data = [
        {
            "field_key": field.key,
            "excel_header": field.excel_header,
            "description": field.description,
            "synonyms": field.synonyms,
        }
        for field in fields
        if not field.passthrough and field.duplicate_of is None
    ]
    return [
        {
            "role": "system",
            "content": (
                "You are a document field localizer and reader. Inspect the "
                "supplied page image and find only fields from the supplied "
                "configuration. A field matches when its printed label on the "
                "page means the same as the field's excel_header, description "
                "or any of its synonyms; printed wording may differ slightly. "
                "For each field you find, return its configured field_key, the "
                "label text as printed, a short lowercase snake_case section_id, "
                "the value exactly as written in the answer area, and separate "
                "normalized label_bbox and value_bbox coordinates. "
                "Coordinates are x0,y0,x1,y1 whole numbers from 0 to 1000 "
                "(0 = left or top edge, 1000 = right or bottom edge), measured "
                "from the image's top-left. The value box must cover the answer "
                "area only, not the label; include all handwriting or comb cells "
                "of the answer. The answer can be to the right of, below or "
                "above its label. Copy the value character by character; join "
                "comb-cell characters into one string and keep spaces between "
                "words. For a tick box, return the text of the ticked option. "
                "Use null for value when the answer area is empty, struck "
                "through or marked N.A. Never guess or complete a value. Omit "
                "fields whose label-to-answer association is unclear. When a "
                "label repeats in several sections, return one entry per "
                "section. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Configured fields:\n"
                + json.dumps(field_data, ensure_ascii=True, separators=(",", ":"))
                + '\nReturn {"fields":[{"field_key":"...","field_label":"...","'
                'section_id":"...","value":"... or null",'
                '"label_bbox":{"x0":0,"y0":0,"x1":0,"y1":0},'
                '"value_bbox":{"x0":0,"y0":0,"x1":0,"y1":0}}]}. '
                "Return an empty fields list if no configured field is clearly "
                "visible. The coordinates must refer to the full supplied page."
            ),
        },
    ]


def page_localization_schema(fields: Sequence[FieldSpec]) -> dict[str, Any]:
    """Constrain direct page proposals to configured field keys and box shapes."""
    keys = list(
        dict.fromkeys(
            field.key
            for field in fields
            if not field.passthrough and field.duplicate_of is None
        )
    )
    bbox_schema = {
        "type": "object",
        "properties": {
            # Whole numbers 0-1000: a free decimal has no digit limit and a
            # greedy decoder can write 0.3333... until the token limit.
            coordinate: {"type": "integer", "minimum": 0, "maximum": _BOX_SCALE}
            for coordinate in ("x0", "y0", "x1", "y1")
        },
        "required": ["x0", "y0", "x1", "y1"],
        "additionalProperties": False,
    }
    # Hard limits the server enforces while decoding. At temperature 0 a model
    # can fall into repeating one character or one entry until the token limit,
    # which cut the JSON and lost the whole batch. Bounded strings and a bounded
    # entry count make such a loop end early with valid JSON.
    return {
        "type": "object",
        "properties": {
            "fields": {
                "type": "array",
                "maxItems": len(keys) * _MAX_SECTIONS_PER_FIELD,
                "items": {
                    "type": "object",
                    "properties": {
                        "field_key": {"type": "string", "enum": keys},
                        "field_label": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": _MAX_LABEL_CHARS,
                        },
                        "section_id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 48,
                            "pattern": "^[a-z0-9_]+$",
                        },
                        "value": {
                            "type": ["string", "null"],
                            "maxLength": _MAX_VALUE_CHARS,
                        },
                        "label_bbox": bbox_schema,
                        "value_bbox": bbox_schema,
                    },
                    "required": [
                        "field_key",
                        "field_label",
                        "section_id",
                        "value",
                        "label_bbox",
                        "value_bbox",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["fields"],
        "additionalProperties": False,
    }


def localize_page_fields(
    client: StructuredVlmClient,
    image: Image.Image,
    fields: Sequence[FieldSpec],
    *,
    page_index: int,
    config_hash: str,
    model_id: str,
    cache: OrderedDict[str, FieldLocalizationBatch],
    configured_timeout_s: float | None = None,
) -> FieldLocalizationBatch:
    """Have Gemma propose normalized boxes directly from a full page image."""
    target_fields = [
        field
        for field in fields
        if not field.passthrough and field.duplicate_of is None
    ]
    if not target_fields:
        return FieldLocalizationBatch()

    messages = build_page_localization_messages(target_fields)
    schema = page_localization_schema(target_fields)
    cache_key = _page_cache_key(
        image,
        target_fields,
        messages,
        config_hash=config_hash,
        model_id=model_id,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached.model_copy(update={"time_ms": 0.0, "cache_hit": True})

    started = time.perf_counter()
    try:
        completion = client.complete_structured(messages, image=image, schema=schema)
    except ReaderError as exc:
        log.info(
            "gemma_localization_request",
            page_number=page_index + 1,
            duration_ms=round(
                getattr(exc, "duration_ms", None)
                or (time.perf_counter() - started) * 1000.0,
                1,
            ),
            configured_timeout_s=(
                getattr(exc, "configured_timeout_s", None) or configured_timeout_s
            ),
            status_code=getattr(exc, "status_code", None),
            exception_category=getattr(exc, "exception_category", type(exc).__name__),
            model_id=getattr(exc, "model_id", None) or model_id,
            image_included=getattr(exc, "image_included", True),
            parse_outcome=getattr(exc, "parse_outcome", "request_error"),
        )
        raise
    if getattr(completion, "done_reason", None) == "length":
        # The answer was cut at the output-token limit; the JSON is incomplete.
        log.warning(
            "gemma_page_answer_cut_off",
            page_number=page_index + 1,
            fields=len(target_fields),
            output_tokens=getattr(completion, "output_tokens", None),
            thinking_chars=getattr(completion, "thinking_chars", 0),
        )
        raise ReaderError(
            "Gemma page answer was cut off at the output-token limit "
            f"(tokens={getattr(completion, 'output_tokens', None)}, "
            f"thinking_chars={getattr(completion, 'thinking_chars', 0)})"
        )
    try:
        localized, rejection_counts = _parse_page_localizations(
            completion.text,
            allowed_keys={field.key for field in target_fields},
            page_index=page_index,
        )
    except ReaderError as exc:
        log.info(
            "gemma_localization_request",
            page_number=page_index + 1,
            duration_ms=round(
                getattr(completion, "duration_ms", None)
                or (time.perf_counter() - started) * 1000.0,
                1,
            ),
            configured_timeout_s=(
                getattr(completion, "configured_timeout_s", None)
                or configured_timeout_s
            ),
            status_code=getattr(completion, "status_code", None),
            exception_category=type(exc).__name__,
            model_id=getattr(completion, "model_id", None) or model_id,
            image_included=getattr(completion, "image_included", True),
            parse_outcome="invalid_format",
        )
        raise
    request_duration_ms = getattr(completion, "duration_ms", None)
    request_timeout_s = (
        getattr(completion, "configured_timeout_s", None) or configured_timeout_s
    )
    request_model_id = getattr(completion, "model_id", None) or model_id
    request_status_code = getattr(completion, "status_code", None)
    image_included = getattr(completion, "image_included", True)
    log.info(
        "gemma_localization_request",
        page_number=page_index + 1,
        duration_ms=round(
            request_duration_ms or (time.perf_counter() - started) * 1000.0,
            1,
        ),
        configured_timeout_s=request_timeout_s,
        status_code=request_status_code,
        exception_category=None,
        model_id=request_model_id,
        image_included=image_included,
        parse_outcome="success",
    )
    response = FieldLocalizationBatch(
        fields=localized,
        rejected_count=sum(rejection_counts.values()),
        rejection_counts=dict(rejection_counts),
        time_ms=request_duration_ms or (time.perf_counter() - started) * 1000.0,
    )
    log.info(
        "gemma_page_localization_complete",
        page_index=page_index,
        configured_fields=len(target_fields),
        localized_fields=len(localized),
        rejected_items=response.rejected_count,
        time_ms=response.time_ms,
    )
    cache[cache_key] = response
    cache.move_to_end(cache_key)
    while len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)
    return response


def _parse_page_localizations(
    text: str,
    *,
    allowed_keys: set[str],
    page_index: int,
) -> tuple[list[FieldLocalization], Counter[str]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReaderError("Gemma page-localization response was invalid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("fields"), list):
        raise ReaderError("Gemma page-localization response has an invalid shape")

    accepted: list[FieldLocalization] = []
    seen: set[tuple[str, BBox, BBox]] = set()
    rejection_counts: Counter[str] = Counter()

    def reject(reason_code: str, field_key: str | None = None) -> None:
        rejection_counts[reason_code] += 1
        log.info(
            "gemma_box_rejected",
            page_number=page_index + 1,
            field_key=field_key if field_key in allowed_keys else None,
            reason_code=reason_code,
        )

    for item in payload["fields"]:
        if not isinstance(item, dict):
            reject("invalid_format")
            continue
        field_key = item.get("field_key")
        if not isinstance(field_key, str):
            reject("invalid_format")
            continue
        if field_key not in allowed_keys:
            reject("no_snap")
            continue
        raw_value = item.get("value")
        if raw_value is not None and not isinstance(raw_value, str):
            reject("invalid_format", field_key)
            continue
        try:
            label_bbox = BBox.model_validate(_scaled_box(item["label_bbox"]))
            value_bbox = BBox.model_validate(_scaled_box(item["value_bbox"]))
            localization = FieldLocalization(
                field_key=field_key,
                field_label=item["field_label"],
                section_id=item["section_id"],
                page_index=page_index,
                label_bbox=label_bbox,
                value_bbox=value_bbox,
                value=(raw_value or "").strip(),
                model_confidence=None,
                method="gemma_page_vlm",
                reason="model_proposed_page_boxes",
            )
        except (KeyError, TypeError, ValidationError) as exc:
            reason_code = _localization_rejection_reason(item, exc)
            reject(reason_code, field_key)
            continue
        signature = (
            localization.field_key,
            localization.label_bbox,
            localization.value_bbox,
        )
        if signature in seen:
            reject("other", field_key)
            continue
        seen.add(signature)
        accepted.append(localization)
    # Overlapping boxes are kept. Several columns legitimately share one printed
    # label (for example two name columns, or address lines that share a
    # "street" label), so Gemma returns the same box for both. Dropping every
    # overlapping pair removed exactly those fields. Each field is still read
    # from its own crop and stays needs_review until a person or a second
    # reader family confirms it.
    return accepted, rejection_counts


def _scaled_box(box: object) -> object:
    """Turn a 0-1000 grid box into 0-1 fractions; leave anything else for validation."""
    if not isinstance(box, dict):
        return box
    scaled: dict[str, object] = {}
    for name, value in box.items():
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        scaled[name] = value / _BOX_SCALE if numeric else value
    return scaled


def _localization_rejection_reason(item: dict[str, object], exc: Exception) -> str:
    for key in ("label_bbox", "value_bbox"):
        box = item.get(key)
        if not isinstance(box, dict):
            continue
        coordinates = [box.get(name) for name in ("x0", "y0", "x1", "y1")]
        numeric_coordinates = [
            value for value in coordinates if isinstance(value, (int, float))
        ]
        if len(numeric_coordinates) == 4 and any(
            not 0.0 <= value <= _BOX_SCALE for value in numeric_coordinates
        ):
            return "out_of_bounds"
    if isinstance(exc, ValidationError) and any(
        "overlap" in error.get("msg", "").lower() for error in exc.errors()
    ):
        return "overlap"
    return "invalid_format"


def select_localization_candidates(
    client: StructuredVlmClient,
    image: Image.Image,
    candidates: Sequence[FieldLocalizationCandidate],
    *,
    page_index: int,
    config_hash: str,
    model_id: str,
    cache: OrderedDict[str, FieldLocalizationBatch],
    padding_fraction: float = 0.04,
    configured_timeout_s: float | None = None,
) -> FieldLocalizationBatch:
    """Select only candidates with both OCR-word and OpenCV support."""
    eligible = [
        candidate
        for candidate in candidates
        if candidate.page_index == page_index and candidate.open_cv_agreement
    ]
    if not eligible:
        return FieldLocalizationBatch(rejected_count=len(candidates))

    messages = build_localization_messages(eligible)
    cache_key = _cache_key(
        image,
        eligible,
        messages,
        config_hash=config_hash,
        model_id=model_id,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached.model_copy(update={"time_ms": 0.0, "cache_hit": True})

    overlay = _render_overlay(image, eligible, padding_fraction=padding_fraction)
    started = time.perf_counter()
    try:
        completion = client.complete_structured(
            messages,
            image=overlay,
            schema=localization_schema(eligible),
        )
    except ReaderError as exc:
        log.info(
            "gemma_localization_request",
            page_number=page_index + 1,
            duration_ms=round(
                getattr(exc, "duration_ms", None)
                or (time.perf_counter() - started) * 1000.0,
                1,
            ),
            configured_timeout_s=(
                getattr(exc, "configured_timeout_s", None) or configured_timeout_s
            ),
            status_code=getattr(exc, "status_code", None),
            exception_category=getattr(exc, "exception_category", type(exc).__name__),
            model_id=getattr(exc, "model_id", None) or model_id,
            image_included=getattr(exc, "image_included", True),
            parse_outcome=getattr(exc, "parse_outcome", "request_error"),
        )
        raise
    try:
        selected_ids, invalid_count = _response_candidate_ids(
            completion.text,
            {candidate.candidate_id for candidate in eligible},
        )
    except ReaderError as exc:
        log.info(
            "gemma_localization_request",
            page_number=page_index + 1,
            duration_ms=round(
                getattr(completion, "duration_ms", None)
                or (time.perf_counter() - started) * 1000.0,
                1,
            ),
            configured_timeout_s=(
                getattr(completion, "configured_timeout_s", None)
                or configured_timeout_s
            ),
            status_code=getattr(completion, "status_code", None),
            exception_category=type(exc).__name__,
            model_id=getattr(completion, "model_id", None) or model_id,
            image_included=getattr(completion, "image_included", True),
            parse_outcome="invalid_format",
        )
        raise
    log.info(
        "gemma_localization_request",
        page_number=page_index + 1,
        duration_ms=round(
            getattr(completion, "duration_ms", None)
            or (time.perf_counter() - started) * 1000.0,
            1,
        ),
        configured_timeout_s=(
            getattr(completion, "configured_timeout_s", None) or configured_timeout_s
        ),
        status_code=getattr(completion, "status_code", None),
        exception_category=None,
        model_id=getattr(completion, "model_id", None) or model_id,
        image_included=getattr(completion, "image_included", True),
        parse_outcome="success",
    )
    selected = set(selected_ids)
    localized = [
        FieldLocalization(
            field_key=candidate.field_key,
            field_label=candidate.field_label,
            section_id="unknown",
            page_index=page_index,
            label_bbox=candidate.label_bbox,
            value_bbox=candidate.value_bbox,
            value=candidate.value,
            model_confidence=None,
            method="hybrid_word_vlm",
            reason=candidate.word_match_method,
        )
        for candidate in eligible
        if candidate.candidate_id in selected
    ]
    for candidate in eligible:
        if candidate.candidate_id in selected:
            _log_outcome(candidate, "vlm_selected")
            _log_outcome(candidate, "snapped")
        else:
            _log_outcome(candidate, "review")

    response = FieldLocalizationBatch(
        fields=localized,
        rejected_count=(len(candidates) - len(localized) + invalid_count),
        rejection_counts={"no_snap": invalid_count} if invalid_count else {},
        time_ms=getattr(completion, "duration_ms", None)
        or (time.perf_counter() - started) * 1000.0,
    )
    cache[cache_key] = response
    cache.move_to_end(cache_key)
    while len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)
    return response


def _render_overlay(
    image: Image.Image,
    candidates: Sequence[FieldLocalizationCandidate],
    *,
    padding_fraction: float,
) -> Image.Image:
    source_box = _union_boxes(
        [
            box
            for candidate in candidates
            for box in (candidate.label_bbox, candidate.value_bbox)
        ]
    )
    crop_spec = CropSpec.from_image(
        image,
        source_box,
        padding_fraction=padding_fraction,
        output_mode="RGB",
    )
    crop: Image.Image = crop_spec.crop(image)
    draw = ImageDraw.Draw(crop)
    crop_box = crop_spec.bbox
    crop_width, crop_height = crop_box.x1 - crop_box.x0, crop_box.y1 - crop_box.y0

    def pixel_box(box: BBox) -> tuple[int, int, int, int]:
        return (
            round((box.x0 - crop_box.x0) / crop_width * crop.width),
            round((box.y0 - crop_box.y0) / crop_height * crop.height),
            round((box.x1 - crop_box.x0) / crop_width * crop.width),
            round((box.y1 - crop_box.y0) / crop_height * crop.height),
        )

    line_width = max(2, round(min(crop.size) / 350))
    for index, candidate in enumerate(candidates, start=1):
        label_box = pixel_box(candidate.label_bbox)
        value_box = pixel_box(candidate.value_bbox)
        draw.rectangle(label_box, outline=(0, 100, 255), width=line_width)
        draw.rectangle(value_box, outline=(255, 40, 40), width=line_width)
        draw.text(
            (value_box[0], max(0, value_box[1] - 14)),
            str(index),
            fill=(255, 40, 40),
        )
    return crop


def _response_candidate_ids(text: str, allowed_ids: set[str]) -> tuple[list[str], int]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReaderError("local VLM selection response was invalid JSON") from exc
    if not isinstance(payload, dict):
        raise ReaderError("local VLM selection response was not a JSON object")
    selected = payload.get("selected_candidate_ids")
    if not isinstance(selected, list):
        raise ReaderError("local VLM selection response has no candidate list")
    accepted: list[str] = []
    rejected = 0
    for candidate_id in selected:
        if not isinstance(candidate_id, str) or candidate_id not in allowed_ids:
            rejected += 1
            continue
        if candidate_id not in accepted:
            accepted.append(candidate_id)
    return accepted, rejected


def _union_boxes(boxes: Sequence[BBox]) -> BBox:
    return BBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )


def _log_outcome(candidate: FieldLocalizationCandidate, outcome: str) -> None:
    log.info(
        "field_localization_outcome",
        field_key=candidate.field_key,
        page_index=candidate.page_index,
        outcome=outcome,
        word_match_outcome=candidate.word_match_method,
        open_cv_agreement=candidate.open_cv_agreement,
    )


def _cache_key(
    image: Image.Image,
    candidates: Sequence[FieldLocalizationCandidate],
    messages: Sequence[dict[str, str]],
    *,
    config_hash: str,
    model_id: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(_PROMPT_VERSION.encode("utf-8"))
    digest.update(config_hash.encode("utf-8"))
    digest.update(model_id.encode("utf-8"))
    digest.update(json.dumps(messages, sort_keys=True).encode("utf-8"))
    digest.update(
        json.dumps(
            [candidate.model_dump(mode="json") for candidate in candidates],
            sort_keys=True,
        ).encode("utf-8")
    )
    rgb = image.convert("RGB")
    digest.update(f"{rgb.width}x{rgb.height}".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _page_cache_key(
    image: Image.Image,
    fields: Sequence[FieldSpec],
    messages: Sequence[dict[str, str]],
    *,
    config_hash: str,
    model_id: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(_PAGE_PROMPT_VERSION.encode("utf-8"))
    digest.update(config_hash.encode("utf-8"))
    digest.update(model_id.encode("utf-8"))
    digest.update(json.dumps(messages, sort_keys=True).encode("utf-8"))
    digest.update(
        json.dumps(
            [field.model_dump(mode="json") for field in fields],
            sort_keys=True,
        ).encode("utf-8")
    )
    rgb = image.convert("RGB")
    digest.update(f"{rgb.width}x{rgb.height}".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()
