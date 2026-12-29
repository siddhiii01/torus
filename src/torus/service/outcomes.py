"""What happened to every column on every page, as counts and codes only.

Answers "why is this column empty?" without any document text: the report holds
page numbers, page types, column keys, outcome codes and totals, nothing read.
It is made from the saved readings, so it needs no model and changes no value.
"""

from __future__ import annotations

import ipaddress
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from torus.config.schemas import FieldSpec, TemplateConfig, TorusConfig
from torus.core.models import ExtractionResult
from torus.readers.general_vlm.transcription import (
    OFF_ROUTE,
    fields_for_text,
    locate_off_route,
    match_label,
)
from torus.service.readings import (
    SavedPage,
    SavedReadings,
    fields_for_page,
    off_route_fields,
)

MATCHED_EXACT = "matched_exact"
MATCHED_FUZZY = "matched_similar_label"
MATCHED_PATTERN = "matched_by_shape"
MATCHED_ASKED = "found_by_the_model"
MATCHED_OFF_ROUTE = "matched_on_unexpected_page_type"
ANSWER_EMPTY = "label_seen_answer_empty"
NOT_SEEN = "label_not_seen"
PIECE_FAILED = "not_seen_and_page_partly_unread"
SKIPPED = "page_skipped_as_blank"
OUTCOMES = (
    MATCHED_EXACT,
    MATCHED_FUZZY,
    MATCHED_PATTERN,
    MATCHED_ASKED,
    MATCHED_OFF_ROUTE,
    ANSWER_EMPTY,
    PIECE_FAILED,
    NOT_SEEN,
    SKIPPED,
)


def page_outcomes(page: SavedPage, template: TemplateConfig) -> dict[str, str]:
    """The best outcome of each column searched on this page."""
    routed = fields_for_page(template, page.page_type, page.also_types)
    if page.skipped:
        return {field.key: SKIPPED for field in routed}
    others = off_route_fields(template, routed)
    found: dict[str, str] = {}

    def note(field: FieldSpec, outcome: str) -> None:
        old = found.get(field.key)
        if old is None or OUTCOMES.index(outcome) < OUTCOMES.index(old):
            found[field.key] = outcome

    for text in page.texts:
        score, by_label = match_label(text.label, routed)
        for field in fields_for_text(text, routed):
            if text.asked_field == field.key:
                note(field, MATCHED_ASKED)
            elif field not in by_label:
                note(field, MATCHED_PATTERN)
            else:
                note(field, MATCHED_EXACT if score == 1.0 else MATCHED_FUZZY)
    for item in locate_off_route(page.texts, routed, others, page_index=page.index):
        assert item.reason == OFF_ROUTE
        note(next(f for f in others if f.key == item.field_key), MATCHED_OFF_ROUTE)
    for text in page.empty:
        for field in match_label(text.label, routed)[1]:
            note(field, ANSWER_EMPTY)
    missing = PIECE_FAILED if page.unread else NOT_SEEN
    return {**{field.key: missing for field in routed}, **found}


def stage_report(
    saved: SavedReadings,
    result: ExtractionResult,
    template: TemplateConfig,
    *,
    settings: Mapping[str, object],
) -> dict[str, Any]:
    pages: list[dict[str, Any]] = []
    per_field: dict[str, Counter[str]] = {}
    totals: Counter[str] = Counter()
    for page in saved.pages:
        outcomes = page_outcomes(page, template)
        for key, outcome in outcomes.items():
            per_field.setdefault(key, Counter())[outcome] += 1
            totals[outcome] += 1
        pages.append(
            {
                "page": page.index + 1,
                "page_type": page.page_type,
                "also_searched_as": page.also_types,
                "skipped_as_blank": page.skipped,
                "partly_unread": page.unread,
                "model_requests": page.requests,
                "answers_read": len(page.texts),
                "labels_with_empty_answer": len(page.empty),
                "columns": outcomes,
            }
        )
    statuses: dict[str, Counter[str]] = {}
    failed_checks: Counter[str] = Counter()
    for row in result.rows:
        for key, value in row.items():
            statuses.setdefault(key, Counter())[value.status.value] += 1
            failed_checks[key] += any(not c.passed for c in value.validator_results)
    return {
        "version": 1,
        "settings": dict(settings),
        "totals": {
            "pages": len(saved.pages),
            "pages_skipped_as_blank": sum(p.skipped for p in saved.pages),
            "pages_partly_unread": sum(p.unread for p in saved.pages),
            "model_requests_for_reading": sum(p.requests for p in saved.pages),
            "answers_read": sum(len(p.texts) for p in saved.pages),
            "answers_on_unmatched_sheet": len(result.unmatched),
            "rows": len(result.rows),
            "column_outcomes": {name: totals[name] for name in OUTCOMES},
        },
        "columns": {
            key: {
                "pages_by_outcome": dict(per_field.get(key, {})),
                "rows_by_status": dict(statuses.get(key, {})),
                "rows_failing_a_check": failed_checks[key],
            }
            for key in sorted({*per_field, *statuses})
        },
        "pages": pages,
    }


def save_report(report: Mapping[str, Any], path: Path) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(report, indent=1), encoding="utf-8")
    os.replace(part, path)


def page_summary(page: SavedPage, template: TemplateConfig) -> list[str]:
    """Log lines naming the columns behind each outcome that needs attention."""
    grouped: dict[str, list[str]] = {}
    for key, outcome in page_outcomes(page, template).items():
        grouped.setdefault(outcome, []).append(key)
    return [
        f"{outcome} ({len(grouped[outcome])}): {', '.join(grouped[outcome])}"
        for outcome in OUTCOMES
        if outcome in grouped
    ]


def endpoint_scope(url: str | None) -> str:
    """Where a server is, without naming it."""
    if not url:
        return "not_configured"
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return "this_computer"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "remote_host"
    if address.is_loopback:
        return "this_computer"
    return "private_network" if address.is_private else "remote_host"


def run_settings(
    config: TorusConfig,
    *,
    readers: Sequence[str],
    remote_url: str | None,
    calibrated: bool,
    second_reader: str | None = None,
) -> dict[str, object]:
    """The settings in force for a run. Names and numbers only: no host, no key."""
    vision = config.pipeline.layout.vision_localization
    classify = config.pipeline.classify
    spec = config.readers.get(vision.reader_name)
    return {
        "reading_model": spec.model if spec is not None else None,
        "page_type_model": classify.vlm.model if classify.vlm.enabled else None,
        "mapping_model": (
            config.pipeline.mapping.model if config.pipeline.mapping.enabled else None
        ),
        "model_server": endpoint_scope(
            remote_url or os.environ.get(classify.vlm.endpoint_env, "").strip()
        ),
        "readers": list(readers),
        "second_reader": second_reader,
        "calibrated": calibrated,
        "confirm_by_rule": config.pipeline.confidence.confirm_by_rule,
        "reading_mode": vision.mode if vision.enabled else "off",
        "second_look": vision.second_look,
        "page_cut": f"{vision.cut} {vision.tile_rows}x{vision.tile_cols}",
        "second_page_type_below": classify.second_type_below,
        "config_hash": config.config_hash,
    }
