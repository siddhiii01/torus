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

from torus.config.schemas import Cardinality, FieldSpec, TemplateConfig
from torus.core.errors import IngestError
from torus.core.models import (
    ExtractionResult,
    FieldValue,
    TranscribedText,
    UnmatchedText,
    ValidationContext,
)
from torus.core.types import FieldStatus
from torus.mapping.addresses import (
    fill_usual_values,
    finish_addresses,
    prepare_addresses,
)
from torus.mapping.answers import words
from torus.mapping.client_rules import apply_client_rules
from torus.mapping.derived import PageFacts, best_documents_first, fill_derived
from torus.mapping.english import in_english
from torus.mapping.llm_client import JsonLlmClient
from torus.mapping.llm_mapper import LlmFieldMapper
from torus.mapping.rows import (
    FieldObservation,
    PageOwner,
    group_address_blocks,
    plan_rows,
)
from torus.readers.general_vlm.transcription import (
    OFF_ROUTE,
    locate_off_route,
    locate_texts,
    unmatched_texts,
)
from torus.service.confirm import confirm_cells
from torus.service.consistency import mark_doubts, name_workplaces
from torus.validate.registry import run_validators

REASON_LEFT_EMPTY = "LEFT EMPTY FOR NOW (leave_empty in the template)"


class SavedPage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    page_type: str | None = None
    doubtful: bool = False
    unread: bool = False
    skipped: bool = Field(default=False, description="Blank page: never sent.")
    also_types: list[str] = Field(
        default_factory=list,
        description="Next most likely page types, searched too when unsure.",
    )
    requests: int = Field(default=0, ge=0, description="Model requests made.")
    quality: float | None = None
    texts: list[TranscribedText] = Field(default_factory=list)
    empty: list[TranscribedText] = Field(
        default_factory=list, description="Labels seen with nothing written."
    )
    set_aside: list[TranscribedText] = Field(
        default_factory=list,
        description="Second readings that seem to be about another row; not used.",
    )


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
    config_hash: str | None = Field(
        default=None, description="Settings the pages were read with."
    )
    asked: bool = Field(
        default=False, description="Read by asking for fields, not by copying pages."
    )

    def reusable_pages(
        self, *, document_id: str, template_id: str, config_hash: str
    ) -> dict[int, SavedPage]:
        """Pages a stopped run already read, if file and settings are the same."""
        same = (self.document_id, self.template_id, self.config_hash) == (
            document_id,
            template_id,
            config_hash,
        )
        return {p.index: p for p in self.pages if same and not p.unread}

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


def readable_fields(template: TemplateConfig) -> list[FieldSpec]:
    return [
        f
        for f in template.scored_fields()
        if f.duplicate_of is None and f.derived is None and f.look_in
    ]


def asking_template(template: TemplateConfig) -> TemplateConfig:
    """The template with the further page types on which fields are asked for."""
    return template.model_copy(
        update={
            "asked": True,
            "fields": [
                f.model_copy(update={"look_in": [*f.look_in, *f.ask_also_on]})
                if f.look_in and not template.asked
                else f
                for f in template.fields
            ],
        }
    )


def fields_for_page(
    template: TemplateConfig, page_type: str | None, also: Sequence[str] = ()
) -> list[FieldSpec]:
    """Columns routed to a page's type(s), or every routed column when none is."""
    readable = readable_fields(template)
    types = {page_type, *also}
    return [f for f in readable if types & set(f.look_in)] or readable


def off_route_fields(
    template: TemplateConfig, routed: Sequence[FieldSpec]
) -> list[FieldSpec]:
    """Columns not expected on a page, whose labels are still worth noticing.

    Address columns are left out: a stray address would add a row to the workbook.
    Their text stays on the unmatched sheet instead.
    """
    keys = {f.key for f in routed}
    return [
        f
        for f in readable_fields(template)
        if f.key not in keys and f.cardinality is not Cardinality.PER_ADDRESS
    ]


def observe_saved(
    saved: SavedReadings, template: TemplateConfig
) -> list[FieldObservation]:
    """The same observations a live transcription run makes from these readings."""
    found: list[FieldObservation] = []
    for page in saved.pages:
        fields = fields_for_page(template, page.page_type, page.also_types)
        others = off_route_fields(template, fields)
        specs = {spec.key: spec for spec in (*fields, *others)}
        located = [
            *locate_texts(page.texts, fields, page_index=page.index),
            *locate_off_route(page.texts, fields, others, page_index=page.index),
        ]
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
                    off_route=item.reason == OFF_ROUTE,
                    page_type=page.page_type,
                    validator_results=run_validators(spec.validators, text, context),
                    localization_method=item.method,
                    second_reader_agrees=item.second_reader_agrees,
                    page_quality=page.quality,
                    model_confidence=item.model_confidence,
                    second_look=item.second_look,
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
            headings=frozenset(words(t.section) for t in page.texts if t.section),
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
    by_rule: bool = False,
    min_confidence: float = 0.9,
) -> ExtractionResult:
    """Rows, rule-filled columns and leftovers: shared by a run and a rebuild."""
    read = [(page.index, page.texts) for page in saved.pages if not page.doubtful]
    observations = name_workplaces(read, observations, template)
    observations = prepare_addresses(read, observations, template)
    observations = mark_doubts(read, observations, template)
    observations = in_english(observations, template)
    observations = best_documents_first(
        observations, page_facts(saved.pages, observations), template
    )
    grouped = group_address_blocks(saved.owners, observations, template)
    plan = plan_rows(saved.owners, grouped, template)
    mapped = LlmFieldMapper(llm_client).map_plan(
        plan,
        template,
        page_texts={p.index: [t.value for t in p.texts] for p in saved.pages},
    )
    mapped = finish_addresses(mapped, plan.rows, template, read)
    rows = fill_derived(
        fill_usual_values(mapped, template),
        template,
        page_count=saved.page_count,
        planned=plan.rows,
        pages=page_facts(saved.pages, observations),
        file_stem=saved.file_stem,
    )
    if by_rule:
        rows = confirm_cells(
            rows, observations, template, min_confidence=min_confidence
        )
    rows = [
        {
            key: FieldValue(
                column_key=key,
                value=None,
                status=FieldStatus.NOT_FOUND,
                confidence=0.0,
                reason=REASON_LEFT_EMPTY,
            )
            if key in template.leave_empty
            else cell
            for key, cell in row.items()
        }
        for row in apply_client_rules(rows, template)
    ]
    unmatched: list[UnmatchedText] = []
    for page in saved.pages:
        # Against the page's own columns: text used from an unexpected page type
        # is listed here as well, so a person sees that it was unusual.
        fields = fields_for_page(template, page.page_type, page.also_types)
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
    saved: SavedReadings,
    template: TemplateConfig,
    *,
    config_hash: str,
    by_rule: bool = False,
    min_confidence: float = 0.9,
) -> ExtractionResult:
    """Make the result again from saved readings; no model is called."""
    if saved.asked:
        template = asking_template(template)
    if template.one_person:  # also for readings saved before the setting existed
        shared = {"person_index": None, "person_role": None}
        owners = [owner.model_copy(update=shared) for owner in saved.owners]
        saved = saved.model_copy(update={"owners": owners})
    return build_result(
        saved,
        observe_saved(saved, template),
        template,
        None,
        config_hash=config_hash,
        by_rule=by_rule,
        min_confidence=min_confidence,
    )
