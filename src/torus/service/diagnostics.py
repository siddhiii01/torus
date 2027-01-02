"""Metadata-only extraction stage diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from typing import Concatenate

from torus.logging import get_logger

log = get_logger(__name__)

_FIELD_STAGES = (
    "fields_considered",
    "labels_matched",
    "value_regions",
    "gemma_boxes",
    "crops_read",
    "crop_read_ok",
    "validator_pass",
    "final_value",
    "confirmed",
)


def _one_at_a_time[**P, R](
    method: Callable[Concatenate[StageFunnel, P], R],
) -> Callable[Concatenate[StageFunnel, P], R]:
    """Several pages can report at the same time; no count may get lost."""

    @wraps(method)
    def locked(self: StageFunnel, /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._lock:
            return method(self, *args, **kwargs)

    return locked


@dataclass
class StageFunnel:
    """Accumulate stage survival counts without retaining document content."""

    _survivors: dict[str, set[tuple[int, int, str]]] = field(
        default_factory=lambda: defaultdict(set)
    )
    _zero_ocr_page_types: Counter[str] = field(default_factory=Counter)
    _crop_outcomes: Counter[str] = field(default_factory=Counter)
    _validator_outcomes: Counter[str] = field(default_factory=Counter)
    _rejection_counts: Counter[str] = field(default_factory=Counter)
    _lock: RLock = field(default_factory=RLock, repr=False, compare=False)

    @_one_at_a_time
    def page(
        self,
        *,
        page_index: int,
        rendered: bool,
        blank_skipped: bool,
        page_type: str | None,
        orientation_applied: bool,
        ocr_attempted: bool,
        ocr_completed: bool,
        ocr_word_count: int,
    ) -> None:
        normalized_type = page_type or "unknown"
        log.info(
            "torus_page_stage",
            page_number=page_index + 1,
            rendered=rendered,
            blank_skipped=blank_skipped,
            page_type=normalized_type,
            orientation_applied=orientation_applied,
            ocr_attempted=ocr_attempted,
            ocr_completed=ocr_completed,
            ocr_word_count=ocr_word_count,
        )
        if ocr_completed and ocr_word_count == 0:
            self._zero_ocr_page_types[normalized_type] += 1

    @_one_at_a_time
    def field_stage(
        self,
        *,
        file_ordinal: int,
        page_index: int,
        field_key: str,
        stage: str,
        outcome: str | None = None,
        reason_code: str | None = None,
        count: int | None = None,
        reader_agreement: float | None = None,
        agreeing_reader_count: int | None = None,
    ) -> None:
        if stage in _FIELD_STAGES and outcome not in {"none", "not_run"}:
            self._survivors[stage].add((file_ordinal, page_index, field_key))
        log.info(
            "torus_field_stage",
            page_number=page_index + 1,
            field_key=field_key,
            stage=stage,
            outcome=outcome,
            reason_code=reason_code,
            count=count,
            reader_agreement=reader_agreement,
            agreeing_reader_count=agreeing_reader_count,
        )

    @_one_at_a_time
    def crop_read(
        self,
        *,
        page_index: int,
        field_key: str,
        outcome: str,
        duration_ms: float,
    ) -> None:
        self._crop_outcomes[outcome] += 1
        log.info(
            "torus_crop_read",
            page_number=page_index + 1,
            field_key=field_key,
            outcome=outcome,
            duration_ms=round(duration_ms, 1),
        )

    @_one_at_a_time
    def rejected_boxes(self, *, page_index: int, reason_code: str, count: int) -> None:
        self._rejection_counts[reason_code] += count
        log.info(
            "torus_gemma_box_rejections",
            page_number=page_index + 1,
            reason_code=reason_code,
            count=count,
        )

    @_one_at_a_time
    def validator(
        self,
        *,
        page_index: int,
        field_key: str,
        outcome: str,
        passed: int,
        failed: int,
    ) -> None:
        self._validator_outcomes[outcome] += 1
        log.info(
            "torus_validator_stage",
            page_number=page_index + 1,
            field_key=field_key,
            outcome=outcome,
            passed=passed,
            failed=failed,
        )

    @_one_at_a_time
    def final_field(
        self,
        *,
        file_ordinal: int,
        row_index: int,
        field_key: str,
        status: str,
        has_value: bool,
    ) -> None:
        identity = (file_ordinal, row_index, field_key)
        if has_value:
            self._survivors["final_value"].add(identity)
        if has_value and status == "confirmed":
            self._survivors["confirmed"].add(identity)
        log.info(
            "torus_field_final",
            field_key=field_key,
            status=status,
            has_value=has_value,
        )

    def counts(self) -> dict[str, int]:
        return {stage: len(self._survivors[stage]) for stage in _FIELD_STAGES}

    def crop_outcomes(self) -> dict[str, int]:
        return {
            outcome: self._crop_outcomes[outcome] for outcome in ("ok", "null", "error")
        }

    def validator_outcomes(self) -> dict[str, int]:
        return {
            outcome: self._validator_outcomes[outcome]
            for outcome in ("passed", "failed", "not_run")
        }

    def rejection_counts(self) -> dict[str, int]:
        return {
            reason: self._rejection_counts[reason]
            for reason in (
                "out_of_bounds",
                "overlap",
                "no_snap",
                "invalid_format",
                "request_failed",
                "other",
            )
        }

    def zero_ocr_page_types(self) -> dict[str, int]:
        return dict(sorted(self._zero_ocr_page_types.items()))

    def top_drops(self, limit: int = 3) -> list[tuple[str, int]]:
        counts = self.counts()
        drops = [
            (f"{left}_to_{right}", max(0, counts[left] - counts[right]))
            for left, right in zip(_FIELD_STAGES, _FIELD_STAGES[1:], strict=False)
        ]
        return sorted(drops, key=lambda item: (-item[1], item[0]))[:limit]


def funnel_table(
    counts: dict[str, int],
    *,
    crop_outcomes: dict[str, int] | None = None,
    validator_outcomes: dict[str, int] | None = None,
    rejection_counts: dict[str, int] | None = None,
) -> str:
    labels = {
        "fields_considered": "Fields considered",
        "labels_matched": "Labels matched",
        "value_regions": "Value regions",
        "gemma_boxes": "Gemma boxes proposed",
        "crops_read": "Fields cropped/read",
        "crop_read_ok": "Fields with readable crop",
        "validator_pass": "Fields passing validators",
        "final_value": "Fields with final value",
        "confirmed": "Confirmed fields",
    }
    lines = [f"{labels[stage]} | {counts.get(stage, 0)}" for stage in _FIELD_STAGES]
    if crop_outcomes is not None:
        lines.extend(
            [
                "",
                "Crop read outcomes",
                *(
                    f"{outcome} | {crop_outcomes.get(outcome, 0)}"
                    for outcome in ("ok", "null", "error")
                ),
            ]
        )
    if validator_outcomes is not None:
        lines.extend(
            [
                "",
                "Validator outcomes",
                *(
                    f"{outcome} | {validator_outcomes.get(outcome, 0)}"
                    for outcome in ("passed", "failed", "not_run")
                ),
            ]
        )
    if rejection_counts is not None:
        lines.extend(
            [
                "",
                "Rejected Gemma boxes by reason",
                *(
                    f"{reason} | {rejection_counts.get(reason, 0)}"
                    for reason in (
                        "out_of_bounds",
                        "overlap",
                        "no_snap",
                        "invalid_format",
                        "request_failed",
                        "other",
                    )
                ),
            ]
        )
    return "\n".join(lines)
