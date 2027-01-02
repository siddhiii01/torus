"""Everything the model read in one file, saved so Excel can be rebuilt offline.

Reading is slow and sends page images to the model server; placing what was read
into columns is neither. After a change to labels or rules the workbook is made
again from this file. It holds document content, exactly like the workbook, so it
is written only beside it and never logged.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Sequence
from datetime import date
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
from torus.core.protocols import Row
from torus.core.types import FieldStatus, FieldType
from torus.mapping.addresses import (
    fill_usual_values,
    finish_addresses,
    prepare_addresses,
)
from torus.mapping.answers import words
from torus.mapping.derived import PageFacts, best_documents_first, fill_derived
from torus.mapping.english import in_english
from torus.mapping.llm_client import JsonLlmClient
from torus.mapping.llm_mapper import LlmFieldMapper
from torus.mapping.rows import (
    MAIN_ADDRESS_GROUP,
    FieldObservation,
    PageOwner,
    PlannedRow,
    group_address_blocks,
    plan_rows,
)
from torus.readers.general_vlm.transcription import (
    OFF_ROUTE,
    compact_text,
    locate_off_route,
    locate_texts,
    unmatched_texts,
)
from torus.service.agreed import (
    agreed,
    parts_of_home,
    sanctioned_by_papers,
    work_without_year,
)
from torus.service.belongs import belonging, without_second_card
from torus.service.chosen import without_money
from torus.service.confirm import confirm_cells
from torus.service.consistency import mark_doubts, name_workplaces
from torus.service.guarantor_rows import add_guarantor_rows
from torus.service.misfits import (
    one_date_format,
    page_dates,
    sanctioned_on,
    without_misfits,
    without_printed,
    without_repeated_rows,
)
from torus.service.one_home import one_home
from torus.service.other_papers import from_other_papers, without_others_ration_card
from torus.service.person_facts import fill_gender
from torus.service.proof import one_number_once, proven
from torus.service.same_file import (
    settle_small_slips,
    tidy_lines,
    typed_copy_first,
    without_own_number,
)
from torus.service.surer_readings import surer_readings
from torus.service.whose import only_the_customers
from torus.validate.format import date_parts, parse_date
from torus.validate.lookup import big_cities, known_states, normalise_place
from torus.validate.registry import run_validators

REASON_LEFT_EMPTY = "LEFT EMPTY FOR NOW (leave_empty in the template)"
_OLDEST = 75
_CHILD = 12
NOTE_FIRST_KEPT = "FIRST READING KEPT"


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


_COUNTRY_CODE = re.compile(r"\s*\+?\s*91[\s\-]*(?=(?:\d[\s\-]*){10}$)")
_STRAY_LETTER = re.compile(r"[A-Za-z]\s?(\d{9,18})")


def _plain_numbers(
    observations: Sequence[FieldObservation],
    saved: SavedReadings,
    template: TemplateConfig,
) -> list[FieldObservation]:
    """Numbers without what is only printed beside them; no digit is changed.

    The country code before the ten digits of a mobile number, and one letter before
    an account number when the same digits stand without it at another place. An
    account number that fails its check is taken from another place that ends in the
    same digits, and a mobile number on the telephone line goes to the mobiles.
    """
    if not template.asked:
        return list(observations)
    everywhere = [compact_text(t.value) for page in saved.pages for t in page.texts]
    numbers = {
        number
        for page in saved.pages
        for t in page.texts
        for number in re.findall(rf"\d{{{_SAME_NUMBER},}}", t.value)
    }
    mobile = next((f for f in template.fields if "indian_mobile" in f.validators), None)
    result: list[FieldObservation] = []
    for item in observations:
        spec = template.field(item.column_key)
        text = item.text
        if spec is not None and "indian_mobile" in spec.validators:
            text = _COUNTRY_CODE.sub("", text)
            if re.fullmatch(r"(?:\d[\s.]*){10}", text.strip()):
                text = re.sub(r"[\s.]", "", text)
        elif (
            spec is not None
            and mobile is not None
            and "indian_landline" in spec.validators
            and (behind := _CODE_AND_MOBILE.fullmatch(text.strip()))
        ):
            # A mobile number written on the telephone line, after the area code.
            text, spec = behind[1], mobile
        elif spec is not None and spec.type is FieldType.ACCOUNT:
            text = _account(item, everywhere, numbers)
        if spec is not None and text != item.text:
            context = ValidationContext(
                column_key=spec.key,
                document_id=saved.document_id,
                page_types=(item.page_type,) if item.page_type else (),
            )
            item = item.model_copy(
                update={
                    "column_key": spec.key,
                    "text": text,
                    "validator_results": run_validators(spec.validators, text, context),
                }
            )
        result.append(item)
    return result


def _named_by_model(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """A field that takes any short text needs the model's choice, not only a label.

    Nothing else can tell an answer from a printed heading beside the same label.
    """
    named = {
        (index, text.asked_field, compact_text(text.value))
        for index, texts in pages
        for text in texts
    }
    loose = {
        f.key
        for f in template.fields
        if "short_text" in f.validators and f.type is not FieldType.ENUM
    }
    return [
        item
        for item in observations
        if item.column_key not in loose
        or (item.page_index, item.column_key, compact_text(item.text)) in named
    ]


_NUMBER_WORDS = frozenset(
    re.findall(
        r"[a-z]+",
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
        "thirty forty fifty sixty seventy eighty ninety hundred thousand lakh "
        "lakhs lac lacs crore crores and only rs rupees",
    )
)
_IN_BRACKETS = re.compile(r"\s*[(\[][^()\[\]]*[)\]]\s*")


def _without_other_kinds(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Fields of any short text: an amount in words or a bracketed note is no answer."""
    loose = {f.key for f in template.fields if "short_text" in f.validators}
    return [
        item
        for item in observations
        if item.column_key not in loose
        or not (
            _IN_BRACKETS.fullmatch(item.text)
            or set(re.findall(r"[a-z]+", item.text.lower())) <= _NUMBER_WORDS
        )
    ]


def _grown_up(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """No date of birth of a child: it is another date on the same paper."""
    signed = sorted(
        day.year
        for _, texts in pages
        for text in texts
        if compact_text(text.label) in ("date", "dated", "dt")
        and isinstance(day := parse_date(text.value), date)
    )
    if not signed:
        return list(observations)
    year = signed[len(signed) // 2]
    limits = {f.key: year - f.youngest for f in template.fields if f.youngest}
    return [
        item
        for item in observations
        if item.column_key not in limits
        or _born_by(item.text, limits[item.column_key], year - _CHILD)
    ]


def _born_by(text: str, latest: int, surely: int) -> bool:
    """30/9/11 is 1911 or 2011: in a loan of 2008 no customer was born then.

    A short year leaves only a child out, for a student of seventeen may sign.
    """
    day = parse_date(text)
    if isinstance(day, date):
        return day.year <= latest
    short = date_parts(text)
    if short is None:
        return True
    return any(surely - _OLDEST <= c + short[2] <= surely for c in (1900, 2000))


def _passbook_accounts(
    saved: SavedReadings, template: TemplateConfig
) -> list[FieldObservation]:
    """The account number printed on a passbook, whatever kind the page was given.

    Account numbers of card, telephone and other bills stay out: only a page that
    calls itself a passbook counts.
    """
    kind = next((k for k in template.document_kinds if k.id == "passbook"), None)
    spec = next((f for f in template.fields if f.type is FieldType.ACCOUNT), None)
    if kind is None or spec is None:
        return []
    words = [compact_text(word) for word in kind.words]
    labels = {compact_text(label) for label in spec.synonyms}
    found: list[FieldObservation] = []
    for page in saved.pages:
        if page.doubtful or page.page_type not in kind.page_types:
            continue
        told = [compact_text(f"{t.section} {t.label} {t.value}") for t in page.texts]
        if not any(word in text for word in words for text in told):
            continue
        for number, text in enumerate(page.texts):
            if compact_text(text.label) not in labels:
                continue
            context = ValidationContext(
                column_key=spec.key,
                document_id=saved.document_id,
                page_types=(page.page_type,),
            )
            checks = run_validators(spec.validators, text.value, context)
            if not all(check.passed for check in checks):
                continue
            found.append(
                FieldObservation(
                    column_key=spec.key,
                    region_id=f"passbook:{page.index}:{number}",
                    page_index=page.index,
                    bbox=text.value_box or text.piece,
                    pdf_label=text.label,
                    text=text.value,
                    confidence=0.0,
                    anchored=True,
                    page_type=page.page_type,
                    in_place=True,
                    validator_results=checks,
                    page_quality=page.quality,
                    model_confidence=text.model_confidence,
                    second_look=text.second_look,
                )
            )
    return found


def _account_on_most_pages(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Of two sound account numbers, the one that more pages show; else both stay."""
    pages: dict[tuple[str, str], set[int]] = {}
    for item in observations:
        spec = template.field(item.column_key)
        if (
            spec is not None
            and spec.type is FieldType.ACCOUNT
            and not item.doubtful_page
            and all(check.passed for check in item.validator_results)
        ):
            key = (item.column_key, compact_text(item.text))
            pages.setdefault(key, set()).add(item.page_index)
    best: dict[str, set[str]] = {}
    for column in {column for column, _ in pages}:
        most = max(len(seen) for (c, _), seen in pages.items() if c == column)
        best[column] = {
            n for (c, n), seen in pages.items() if c == column and len(seen) == most
        }
    return [
        item.model_copy(update={"doubt": "another account number is on more pages"})
        if len(best.get(item.column_key, ())) == 1
        and compact_text(item.text) not in best[item.column_key]
        and item.doubt is None
        else item
        for item in observations
    ]


def _account(
    item: FieldObservation, everywhere: Sequence[str], numbers: Collection[str]
) -> str:
    """The account number of an answer that also holds something else."""
    text = item.text
    stray = _STRAY_LETTER.fullmatch(text.strip())
    if stray and any(other.startswith(stray[1]) for other in everywhere):
        return stray[1]
    if all(check.passed for check in item.validator_results):
        return text
    first, *more = (part.strip() for part in text.split("/"))
    if more and re.fullmatch(rf"\d{{{_SAME_NUMBER},}}", first):
        return first  # two accounts written in one place
    digits = re.sub(r"\D", "", text)
    whole = max((n for n in numbers if n.endswith(digits)), key=len, default="")
    if len(digits) >= _SAME_NUMBER and all(
        whole.endswith(n) for n in numbers if n.endswith(digits)
    ):
        return whole or text
    return text


_CODE_AND_MOBILE = re.compile(r"0\d{2,4}[\s\-/]+([6-9]\d{9})")
_SAME_NUMBER = 8  # this many equal digits are not equal by chance
_INVENTED_ANSWERS = 5  # different answers of one strip the model was guessing at
_INVENTED_SHARE = 2 / 3
_GUESSED = 0.5


def _invented(texts: Sequence[TranscribedText]) -> list[TranscribedText]:
    """Answers from a strip where the model was mostly guessing.

    Shown only printed terms, a model may fill in a form it knows. Single words of
    that form, such as a gender, then look certain; the strip as a whole does not.
    """
    strips: dict[tuple[float, float], list[TranscribedText]] = {}
    for text in texts:
        if text.asked_field is not None and text.second_look != "changed":
            strips.setdefault((text.piece.y0, text.piece.y1), []).append(text)
    found: list[TranscribedText] = []
    for (top, bottom), own in strips.items():
        sure = {(t.label, t.value): t.model_confidence for t in own}
        known = [value for value in sure.values() if value is not None]
        guessed = sum(value < _GUESSED for value in known)
        if guessed >= _INVENTED_ANSWERS and guessed >= _INVENTED_SHARE * len(known):
            found += [t for t in texts if (t.piece.y0, t.piece.y1) == (top, bottom)]
    return found


def _without_invented(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
) -> tuple[list[tuple[int, Sequence[TranscribedText]]], list[FieldObservation]]:
    """Leave such strips out, except what was also read somewhere else."""
    kept: list[tuple[int, Sequence[TranscribedText]]] = []
    gone: set[tuple[int, str, str]] = set()
    invented = {index: _invented(texts) for index, texts in pages}
    if not any(invented.values()):
        return list(pages), list(observations)
    ids = {id(text) for texts in invented.values() for text in texts}
    sound = {
        compact_text(t.value) for _, texts in pages for t in texts if id(t) not in ids
    }
    for index, texts in pages:
        drop = [t for t in invented[index] if compact_text(t.value) not in sound]
        gone |= {(index, words(t.label), compact_text(t.value)) for t in drop}
        dropped = {id(t) for t in drop}
        kept.append((index, [t for t in texts if id(t) not in dropped]))
    return kept, [
        item.model_copy(update={"doubtful_page": True})
        if (item.page_index, words(item.pdf_label or ""), compact_text(item.text))
        in gone
        else item
        for item in observations
    ]


def _one_word_per_choice(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "M" and "Male" are one answer; a text that names no choice is none."""
    result: list[FieldObservation] = []
    for item in observations:
        spec = template.field(item.column_key)
        if spec is None or spec.type is not FieldType.ENUM:
            result.append(item)
            continue
        if spec.value_pattern and not re.search(
            rf"\b(?:{spec.value_pattern})\b", item.text.upper()
        ):
            continue
        # words() drops the vowel signs of Indian letters: look the word up whole.
        choices = spec.output.value_map
        known = choices.get(words(item.text)) or choices.get(item.text.strip(" .:"))
        label = words(item.pdf_label or "")
        if known and len(label) > 1 and label in choices and not item.text.isascii():
            continue  # "Female" beside its own translation: a printed choice
        result.append(item.model_copy(update={"text": known}) if known else item)
    return result


def _no_place_as_line(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A line that holds only a big city or a state is no address line."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    places = {
        words(item.text)
        for item in observations
        if normalise_place(item.text) in big_cities()
        or known_states().canonical(item.text) is not None
    }
    lines = {
        (item.page_index, item.section_id, item.column_key)
        for item in observations
        if item.column_key in parts.lines and words(item.text) not in places
    }
    return [
        item
        for item in observations
        if item.column_key not in parts.lines
        or words(item.text) not in places
        or (item.page_index, item.section_id, item.column_key) not in lines
    ]


def _mapped(
    saved: SavedReadings,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    llm_client: JsonLlmClient | None,
) -> tuple[list[Row], list[PlannedRow], list[FieldObservation]]:
    """The rows before the rule-filled columns, their plan, and what they rest on."""
    read: list[tuple[int, Sequence[TranscribedText]]] = [
        (page.index, page.texts) for page in saved.pages if not page.doubtful
    ]
    if template.asked:
        read, observations = _without_invented(read, observations)
        observations = _one_word_per_choice(observations, template)
    if template.asked:
        observations = _named_by_model(read, observations, template)
    if template.asked:
        observations = _without_other_kinds(observations, template)
        observations = _grown_up(read, observations, template)
        observations = [*observations, *_passbook_accounts(saved, template)]
        observations = without_own_number(saved.file_stem, observations, template)
        observations = without_money(saved.file_stem, observations, template)
        observations = without_misfits(read, observations, template, saved.file_stem)
        observations = without_second_card(read, observations, template)
        observations = only_the_customers(read, observations, template, saved.file_stem)
        observations = belonging(read, observations, template, saved.file_stem)
        kinds = {page.index: page.page_type for page in saved.pages}
        observations = agreed(read, observations, template, kinds)
        every = [(page.index, page.texts) for page in saved.pages]
        observations = proven(every, observations, template, saved.file_stem)
        dated = page_dates(read, kinds)
        observations = [
            item
            for item in sanctioned_on(read, [*observations, *dated], template)
            if template.field(item.column_key) is not None
        ]
        observations = sanctioned_by_papers(read, kinds, observations, template)
    observations = _plain_numbers(observations, saved, template)
    if template.asked:
        observations = _account_on_most_pages(observations, template)
    if template.asked:
        observations = settle_small_slips(read, observations, template)
    observations = name_workplaces(read, observations, template)
    written = without_printed(read, template) if template.asked else read
    observations = prepare_addresses(written, observations, template)
    if template.asked:
        observations = parts_of_home(observations, template)
        observations = typed_copy_first(read, observations, template, kinds)
        observations = _no_place_as_line(observations, template)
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
    if template.asked:
        mapped = one_date_format(tidy_lines(mapped, template), template)
        mapped, rows = without_repeated_rows(mapped, plan.rows, template)
        mapped = one_home(read, mapped, observations, template, kinds, every)
        mapped = one_number_once(work_without_year(mapped, template), template)
        mapped, planned = without_repeated_rows(mapped, rows, template)
        return mapped, planned, list(observations)
    return mapped, plan.rows, list(observations)


def _without_second_look(saved: SavedReadings) -> SavedReadings | None:
    """The readings as if nothing had been read differently; None without a look."""
    if not any(t.second_look for page in saved.pages for t in page.texts):
        return None
    pages = [
        page.model_copy(
            update={
                "texts": [
                    text.model_copy(update={"second_look": None})
                    for text in page.texts
                    if text.second_look != "changed"
                    # A guess that the closer look could not find does not return.
                    and not (
                        text.second_look == "not_found"
                        and (text.model_confidence or 0.0) < _GUESSED
                    )
                ]
            }
        )
        for page in saved.pages
    ]
    return saved.model_copy(update={"pages": pages})


def _nothing_lost(
    rows: Sequence[Row],
    planned: Sequence[PlannedRow],
    before: Sequence[Row],
    planned_before: Sequence[PlannedRow],
    template: TemplateConfig,
) -> list[Row]:
    """A second look may improve a cell, never empty one: the first value returns."""

    def place(row: PlannedRow) -> tuple[int | None, str | None]:
        return row.person_index, row.address_group or MAIN_ADDRESS_GROUP

    old = {place(p): row for p, row in zip(planned_before, before, strict=True)}
    lines = template.address_parts.lines if template.address_parts else []
    result: list[Row] = []
    for plan, row in zip(planned, rows, strict=True):
        now = dict(row)
        for key, first in old.get(place(plan), {}).items():
            if not first.value or (key in now and now[key].value):
                continue
            text = compact_text(first.value)
            if key in lines and any(
                text in compact_text(now[k].value or "") for k in lines if k in now
            ):
                continue  # the same words now stand in another line
            reason = "; ".join(filter(None, [NOTE_FIRST_KEPT, first.reason]))
            now[key] = first.model_copy(
                update={"status": FieldStatus.NEEDS_REVIEW, "reason": reason}
            )
        result.append(now)
    return result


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
    mapped, planned, observations = _mapped(saved, observations, template, llm_client)
    first = _without_second_look(saved)
    if template.asked and first is not None:
        before, plan_before, _ = _mapped(
            first, observe_saved(first, template), template, None
        )
        mapped = _nothing_lost(mapped, planned, before, plan_before, template)
    if template.asked:
        texts = [(page.index, page.texts) for page in saved.pages]
        mapped = from_other_papers(mapped, saved.pages, template)
        mapped = fill_gender(mapped, texts, template)
        papers = [(p.index, p.texts) for p in saved.pages if not p.doubtful]
        mapped = surer_readings(mapped, papers, template)
        mapped, planned = add_guarantor_rows(mapped, planned, papers, template)
        mapped = without_others_ration_card(mapped, saved.pages, template)
    rows = fill_derived(
        fill_usual_values(mapped, template),
        template,
        page_count=saved.page_count,
        planned=planned,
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
        for row in rows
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
