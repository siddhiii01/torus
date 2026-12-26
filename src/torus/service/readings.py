"""Everything the model read in one file, saved so Excel can be rebuilt offline.

Reading is slow and sends page images to the model server; placing what was read
into columns is neither. After a change to labels or rules the workbook is made
again from this file. It holds document content, exactly like the workbook, so it
is written only beside it and never logged.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.errors import IngestError
from torus.core.models import (
    ExtractionResult,
    TranscribedText,
    UnmatchedText,
    ValidationContext,
)
from torus.mapping.derived import PageFacts, fill_derived
from torus.mapping.llm_client import JsonLlmClient
from torus.mapping.llm_mapper import LlmFieldMapper
from torus.mapping.rows import (
    FieldObservation,
    PageOwner,
    group_address_blocks,
    plan_rows,
)
from torus.readers.general_vlm.transcription import locate_texts, unmatched_texts
from torus.validate.registry import run_validators


class SavedPage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    page_type: str | None = None
    doubtful: bool = False
    unread: bool = False
    texts: list[TranscribedText] = Field(default_factory=list)


class SavedReadings(BaseModel):
    """One input file's readings, without any decision made from them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = 1
    file_stem: str
    document_id: str
    template_id: str
    page_count: int | None = Field(description="None when the file was cut short.")
    owners: list[PageOwner]
    pages: list[SavedPage]

    def save(self, path: Path) -> None:
        """Replace ``path`` whole: a stopped run must not leave half a file."""
        part = path.with_name(path.name + ".part")
        part.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        os.replace(part, path)

    @classmethod
    def load(cls, path: Path) -> SavedReadings:
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            # No detail: a validation message would quote document text.
            raise IngestError(f"{path.name} is not a saved readings file") from exc


def fields_for_page(template: TemplateConfig, page_type: str | None) -> list[FieldSpec]:
    """Columns routed to a page type, or every routed column when it has none."""
    readable = [
        f
        for f in template.scored_fields()
        if f.duplicate_of is None and f.derived is None and f.look_in
    ]
    return [f for f in readable if page_type in f.look_in] or readable


def observe_saved(
    saved: SavedReadings, template: TemplateConfig
) -> list[FieldObservation]:
    """The same observations a live transcription run makes from these readings."""
    found: list[FieldObservation] = []
    for page in saved.pages:
        fields = fields_for_page(template, page.page_type)
        specs = {spec.key: spec for spec in fields}
        located = locate_texts(page.texts, fields, page_index=page.index)
        for number, item in enumerate(located):
            text = item.value.strip()
            if not text:
                continue
            spec = specs[item.field_key]
            context = ValidationContext(
                column_key=spec.key,
                document_id=saved.document_id,
                page_types=(page.page_type,) if page.page_type else (),
            )
            found.append(
                FieldObservation(
                    column_key=spec.key,
                    region_id=f"saved:{page.index}:{number}:{spec.key}",
                    page_index=page.index,
                    bbox=item.value_bbox,
                    pdf_label=item.field_label,
                    text=text,
                    confidence=0.0,
                    anchored=True,
                    doubtful_page=page.doubtful,
                    page_type=page.page_type,
                    validator_results=run_validators(spec.validators, text, context),
                    localization_method=item.method,
                    section_id=item.section_id,
                )
            )
    return found


def page_facts(
    pages: Sequence[SavedPage], observations: Sequence[FieldObservation]
) -> list[PageFacts]:
    columns: dict[int, set[str]] = {}
    for item in observations:
        columns.setdefault(item.page_index, set()).add(item.column_key)
    return [
        PageFacts(
            index=page.index,
            page_type=page.page_type,
            text=" ".join(
                part for t in page.texts for part in (t.section, t.label, t.value)
            ),
            columns_found=frozenset(columns.get(page.index, ())),
        )
        for page in pages
    ]


def build_result(
    saved: SavedReadings,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    llm_client: JsonLlmClient | None,
    *,
    config_hash: str,
) -> ExtractionResult:
    """Rows, rule-filled columns and leftovers: shared by a run and a rebuild."""
    grouped = group_address_blocks(saved.owners, observations, template)
    plan = plan_rows(saved.owners, grouped, template)
    rows = fill_derived(
        LlmFieldMapper(llm_client).map_plan(plan, template),
        template,
        page_count=saved.page_count,
        planned=plan.rows,
        pages=page_facts(saved.pages, observations),
        file_stem=saved.file_stem,
    )
    fields = template.scored_fields()
    unmatched: list[UnmatchedText] = []
    for page in saved.pages:
        unmatched.extend(unmatched_texts(page.texts, fields, page_index=page.index))
    return ExtractionResult(
        document_id=saved.document_id,
        template_id=template.id,
        rows=rows,
        config_hash=config_hash,
        unmatched=unmatched,
        unread_pages=[page.index for page in saved.pages if page.unread],
    )


def rebuild(
    saved: SavedReadings, template: TemplateConfig, *, config_hash: str
) -> ExtractionResult:
    """Make the result again from saved readings; no model is called."""
    return build_result(
        saved, observe_saved(saved, template), template, None, config_hash=config_hash
    )
