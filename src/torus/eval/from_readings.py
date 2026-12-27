"""How right a real run was, from its saved readings and the labelled answers.

``torus run`` saves what it read. This scores those files again and again while
rules change, without sending a page anywhere. A run is matched to its labelled
case by the PDF's content, so file names do not matter. The report has column
keys and numbers only, never a value.

Counted for every labelled answer (a column left out of the labels is not
counted; an answer labelled empty must come back empty):

* ``exact``: right by the column's own comparison rule;
* ``not_found``: there is an answer, but the run gave none;
* ``wrong``: the run gave another value;
* ``review``: left for a person;
* ``silent_errors``: wrong and yet confirmed. This must be zero.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from torus.config import load_config
from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.errors import EvalError, IngestError
from torus.core.models import ExtractionResult, FieldValue
from torus.core.types import FieldStatus
from torus.eval.align import align_rows
from torus.eval.match import values_match
from torus.eval.metrics import safe_div
from torus.eval.normalize import as_text, collapse_ws, is_empty
from torus.eval.schema import ExpectedCell, Split
from torus.eval.score import _aliases_for_field, _fuzzy_threshold
from torus.eval.validate import ValidatedCase, validate_testset
from torus.ingest.hashing import file_sha256
from torus.mapping.answers import edit_distance
from torus.service.readings import SavedReadings, rebuild


class Tally(BaseModel):
    """Counts for one column, field type or page type."""

    model_config = ConfigDict(extra="forbid")

    answers: int = 0
    exact: int = 0
    wrong: int = 0
    not_found: int = 0
    review: int = 0
    confirmed: int = 0
    silent_errors: int = 0
    characters: int = 0
    character_errors: int = 0

    def add(self, spec_ok: bool, value: ExpectedCell, gold: ExpectedCell) -> None:
        self.answers += 1
        missing = is_empty(value) and not is_empty(gold)
        self.exact += spec_ok
        self.not_found += missing
        self.wrong += not spec_ok and not missing
        right = collapse_ws(as_text(gold)).casefold()
        self.characters += len(right)
        self.character_errors += edit_distance(
            collapse_ws(as_text(value)).casefold(), right
        )

    def rates(self) -> dict[str, float]:
        return {
            "exact": safe_div(self.exact, self.answers),
            "wrong": safe_div(self.wrong, self.answers),
            "not_found": safe_div(self.not_found, self.answers),
            "review": safe_div(self.review, self.answers),
            "silent_error": safe_div(self.silent_errors, self.answers),
            # Can pass 1.0 when far too much text was read.
            "character_error": safe_div(self.character_errors, self.characters),
        }


class ReadingsReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    set_id: str
    template_id: str
    config_hash: str
    confirm_by_rule: bool
    cases_labelled: int
    cases_scored: int
    cases_without_run: list[str] = Field(default_factory=list)
    rows_labelled: int = 0
    rows_missing: int = 0
    rows_extra: int = 0
    pages: int = 0
    model_requests: int = 0
    total: Tally = Field(default_factory=Tally)
    by_column: dict[str, Tally] = Field(default_factory=dict)
    by_field_type: dict[str, Tally] = Field(default_factory=dict)
    by_page_type: dict[str, Tally] = Field(default_factory=dict)


def evaluate_readings(
    *,
    set_id: str,
    readings_dir: Path,
    split: Split | None = Split.DEV,
    data_dir: Path | None = None,
    config_dir: str | None = None,
    by_rule: bool = False,
) -> ReadingsReport:
    config = load_config(config_dir)
    cases = validate_testset(set_id, data_dir=data_dir, split=split)
    if not cases:
        raise EvalError(f"test set {set_id!r} has no labelled cases for this split")
    template_ids = {case.meta.template_id for case in cases}
    if len(template_ids) != 1 or not template_ids <= set(config.templates):
        raise EvalError("the test set must use exactly one known template")
    template = config.templates[template_ids.pop()]
    runs = _runs_by_document(readings_dir, template.id)
    if not runs:
        raise EvalError("no saved readings for this template in that folder")
    report = ReadingsReport(
        set_id=set_id,
        template_id=template.id,
        config_hash=config.config_hash,
        confirm_by_rule=by_rule,
        cases_labelled=len(cases),
        cases_scored=0,
    )
    for case in cases:
        saved = runs.get(file_sha256(case.source_path))
        if saved is None:
            report.cases_without_run.append(case.case_id)
            continue
        result = rebuild(
            saved,
            template,
            config_hash=config.config_hash,
            by_rule=by_rule,
            min_confidence=config.pipeline.confidence.confirm_min_model_confidence,
        )
        report.cases_scored += 1
        report.pages += len(saved.pages)
        report.model_requests += sum(page.requests for page in saved.pages)
        _score_case(report, case, saved, result, template)
    if not report.cases_scored:
        raise EvalError("no labelled case has a saved run; run torus on its PDF first")
    return report


def _runs_by_document(folder: Path, template_id: str) -> dict[str, SavedReadings]:
    """The newest run of each document; unreadable files are left out."""
    if not folder.is_dir():
        raise EvalError(f"not a folder: {folder.name}")
    found: dict[str, SavedReadings] = {}
    files = sorted(
        folder.rglob("*_readings.json"), key=lambda path: path.stat().st_mtime
    )
    for path in files:
        try:
            saved = SavedReadings.load(path)
        except IngestError:
            continue
        if saved.template_id == template_id:
            found[saved.document_id] = saved
    return found


def _score_case(
    report: ReadingsReport,
    case: ValidatedCase,
    saved: SavedReadings,
    result: ExtractionResult,
    template: TemplateConfig,
) -> None:
    aligned = align_rows(case.expected.rows, result.rows, template.row_key)
    report.rows_labelled += len(case.expected.rows)
    report.rows_missing += len(aligned.unmatched_gold)
    report.rows_extra += len(aligned.unmatched_pred)
    # A missing row counts as every one of its answers not found.
    pairs = [*aligned.pairs, *((gold, {}) for gold in aligned.unmatched_gold)]
    page_types = {page.index: page.page_type or "unknown" for page in saved.pages}
    for gold_row, row in pairs:
        for spec in template.scored_fields():
            if spec.key not in gold_row:
                continue
            gold = gold_row[spec.key]
            cell = row.get(spec.key)
            cell = cell if isinstance(cell, FieldValue) else None
            if is_empty(gold) and (cell is None or is_empty(cell.value)):
                continue
            for tally in _tallies(report, spec, cell, page_types):
                _count(tally, spec, cell, gold, template)


def _tallies(
    report: ReadingsReport,
    spec: FieldSpec,
    cell: FieldValue | None,
    page_types: dict[int, str],
) -> list[Tally]:
    source = (
        page_types.get(cell.evidence[0].page_index, "unknown")
        if cell is not None and cell.evidence
        else "no page"
    )
    return [
        report.total,
        report.by_column.setdefault(spec.key, Tally()),
        report.by_field_type.setdefault(spec.type.value, Tally()),
        report.by_page_type.setdefault(source, Tally()),
    ]


def _count(
    tally: Tally,
    spec: FieldSpec,
    cell: FieldValue | None,
    gold: ExpectedCell,
    template: TemplateConfig,
) -> None:
    value = cell.value if cell is not None else None
    right = values_match(
        spec,
        value,
        gold,
        fuzzy_threshold=_fuzzy_threshold(template),
        aliases=_aliases_for_field(template, spec.key),
    )
    tally.add(right, value, gold)
    if cell is None:
        return
    tally.review += cell.status is FieldStatus.NEEDS_REVIEW
    confirmed = cell.status is FieldStatus.CONFIRMED
    tally.confirmed += confirmed
    tally.silent_errors += confirmed and not right


def report_payload(report: ReadingsReport) -> dict[str, Any]:
    payload = report.model_dump(mode="json")
    payload["total"]["rates"] = report.total.rates()
    for group in ("by_column", "by_field_type", "by_page_type"):
        for name, tally in getattr(report, group).items():
            payload[group][name]["rates"] = tally.rates()
    payload["requests_per_page"] = safe_div(report.model_requests, report.pages)
    return payload


def write_report(report: ReadingsReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_payload(report), indent=1), encoding="utf-8")
    return path


def format_total(report: ReadingsReport) -> str:
    total = report.total
    worst = Counter(
        {key: t.wrong + t.not_found for key, t in report.by_column.items()}
    ).most_common(5)
    lines = [
        f"cases scored: {report.cases_scored} of {report.cases_labelled}",
        f"answers: {total.answers}; right {total.exact}; wrong {total.wrong}; "
        f"not found {total.not_found}",
        f"confirmed {total.confirmed}, of which wrong: {total.silent_errors}",
        "columns with most errors: "
        + (", ".join(f"{key} ({n})" for key, n in worst if n) or "none"),
    ]
    return "\n".join(lines)
