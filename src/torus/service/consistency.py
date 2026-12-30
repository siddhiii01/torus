"""Answers that other text on the same paper speaks against.

Two plain comparisons, both set in the template: the title of a person ("Mr.") with
the ticked gender in the same section, and the name on an identity card with the names
on the other papers. Nothing is corrected here. An answer against the title is only
marked, so that one without such a doubt is used first. A card in another person's name
is not about this customer: its answers stay in the notes and fill no cell and no row.
"""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import Cardinality, FieldSpec, TemplateConfig
from torus.core.models import TranscribedText
from torus.core.types import FieldType
from torus.mapping.answers import words
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import carry_sections, section_key

_SAME_NAME_WORD = 0.7  # one word this alike: the same person, badly read
_UNKNOWN = "unknown"


def titles_by_section(
    texts: Sequence[TranscribedText], template: TemplateConfig
) -> dict[str, tuple[str, str]]:
    """For each section of a page: the title written there and what it implies.

    A section with two different titles says nothing. Without a heading, a title
    counts only when it is the only one on the page.
    """
    check = template.title_check
    if check is None:
        return {}
    labels = {words(label) for label in check.labels}
    implied = {words(title): value for title, value in check.titles.items()}
    found: dict[str, dict[str, str]] = {}
    for text in carry_sections(texts):
        value = implied.get(words(text.value))
        if value is not None and words(text.label) in labels:
            section = section_key(text.section)
            found.setdefault(section, {}).setdefault(value, text.value.strip())
    if len(found) > 1:
        found.pop(_UNKNOWN, None)
    return {
        section: (written, value)
        for section, values in found.items()
        if len(values) == 1
        for value, written in values.items()
    }


def title_against(
    spec: FieldSpec,
    value: str,
    section: str,
    titles: dict[str, tuple[str, str]],
    template: TemplateConfig,
) -> str | None:
    """The title that contradicts this answer, as written; None when none does."""
    check = template.title_check
    if check is None or spec.key != check.field or section not in titles:
        return None
    meaning = {words(k): words(v) for k, v in (spec.output.value_map or {}).items()}
    known = set(meaning.values())
    said = meaning.get(words(value), words(value))
    title, implied = titles[section]
    return title if said in known and said != words(implied) else None


def mark_doubts(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    titles = {index: titles_by_section(texts, template) for index, texts in pages}
    strangers = _cards_of_others(observations, template)
    result: list[FieldObservation] = []
    for item in observations:
        spec = template.field(item.column_key)
        doubt = None
        if spec is not None:
            title = title_against(
                spec,
                item.text,
                item.section_id or _UNKNOWN,
                titles.get(item.page_index, {}),
                template,
            )
            if title is not None:
                doubt = f"the title there is {title}"
            elif item.page_index in strangers:
                doubt = f"the card is in the name of {strangers[item.page_index]}"
                item = item.model_copy(update={"doubtful_page": True})
        result.append(item.model_copy(update={"doubt": doubt}) if doubt else item)
    return result


def name_workplaces(
    pages: Sequence[tuple[int, Sequence[TranscribedText]]],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """Address answers that follow an employer's name, moved to the workplace.

    The printed heading of such a block is sometimes cut off or read as other words.
    Nothing moves when the heading names a home or another person, or when the file
    has no home address beside it: then the firm itself may be the customer.
    """
    if not template.workplace_labels or not template.address_row_sections:
        return list(observations)
    home = {words(w) for w in template.main_address_words}
    others = {words(w) for w in template.secondary_sections}

    def says(section: str, names: set[str]) -> bool:
        return any(f" {name} " in f" {words(section)} " for name in names)

    def is_address(item: FieldObservation) -> bool:
        spec = template.field(item.column_key)
        return spec is not None and spec.type is FieldType.ADDRESS

    homes = {
        item.page_index
        for item in observations
        if is_address(item) and says(item.section_id or "", home)
    }
    if not homes:
        return list(observations)
    columns: dict[tuple[int, str, str], bool] = {}
    phones: set[tuple[int, str, str]] = set()  # a mobile does not end the block
    for item in observations:
        spec = template.field(item.column_key)
        key = (
            item.page_index,
            item.section_id or _UNKNOWN,
            words(item.pdf_label or ""),
        )
        if spec is not None and spec.type is FieldType.PHONE_IN:
            phones.add(key)
        if spec is not None and spec.cardinality is Cardinality.PER_ADDRESS:
            columns[key] = columns.get(key, False) or is_address(item)
    labels = {words(label) for label in template.workplace_labels}
    moved: set[tuple[int, str, str]] = set()
    for index, texts in pages:
        block: list[tuple[int, str, str]] | None = None
        piece = None
        for text in carry_sections(texts):
            section = section_key(text.section)
            key = (index, section, words(text.label))
            if text.piece != piece or text.second_look == "changed":
                block, piece = None, text.piece
            if words(text.label) in labels and words(text.value):
                block = (
                    [] if not (says(section, home) or says(section, others)) else None
                )
            elif block is not None and key in columns:
                if says(section, home) or says(section, others):
                    block = None
                    continue
                block.append(key)
                if any(columns[k] for k in block):
                    moved.update(block)
            elif block and key not in phones:
                block = None  # the address ended
    place = template.address_row_sections[0]
    # The same heading and label elsewhere on the page would be another address.
    return [
        item.model_copy(update={"section_id": place})
        if (item.page_index, item.section_id or _UNKNOWN, words(item.pdf_label or ""))
        in moved
        else item
        for item in observations
    ]


def _cards_of_others(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> dict[int, str]:
    """Identity cards with a readable name that resembles no name elsewhere."""
    on_cards: dict[int, list[str]] = {}
    elsewhere: set[str] = set()
    for item in observations:
        spec = template.field(item.column_key)
        if spec is None or spec.type is not FieldType.NAME or not _sound(item):
            continue
        if item.page_type in template.address_row_page_types:
            on_cards.setdefault(item.page_index, []).append(item.text)
        elif not item.doubtful_page:
            elsewhere |= _name_words(item.text)
    if not elsewhere:
        return {}
    return {
        page: names[0]
        for page, names in on_cards.items()
        if (own := {w for name in names for w in _name_words(name)})
        and not any(
            SequenceMatcher(None, a, b).ratio() >= _SAME_NAME_WORD
            for a in own
            for b in elsewhere
        )
    }


def _sound(item: FieldObservation) -> bool:
    return all(result.passed for result in item.validator_results)


def _name_words(text: str) -> set[str]:
    """Words long enough to compare, in Latin letters: scripts cannot be compared."""
    return {w for w in words(text).split() if len(w) > 2 and w.isascii()}
