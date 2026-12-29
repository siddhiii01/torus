"""Ticked choices measured on the page, put beside what the model read.

Only for columns whose choices are listed in the template (``tick_choices``), in
their printed order. The measured choice replaces a different reading in the same
section; the replaced one is kept with the readings that were set aside. A row
that cannot be measured, or whose section is unknown, changes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image

from torus.config.schemas import FieldSpec
from torus.core.models import BBox, TranscribedText
from torus.layout.tick_row import marked_choice, usual_line_height
from torus.mapping.answers import words
from torus.output.page_images import Word
from torus.readers.general_vlm.transcription import (
    carry_sections,
    fields_for_label,
    section_key,
)
from torus.service.second_look import find_labels

_SAME_ROW = 0.008  # of the page height
_NEAR = 0.05  # a heading known only further up may have been followed by another
_BELOW = 0.02


def measure_ticks(
    texts: Sequence[TranscribedText],
    image: Image.Image,
    on_page: Sequence[Word],
    fields: Sequence[FieldSpec],
) -> tuple[list[TranscribedText], list[TranscribedText], int]:
    """The answers with measured ticks, those replaced, and how many were measured."""
    kept = list(texts)
    replaced: list[TranscribedText] = []
    measured = 0
    asked = [field for field in fields if field.tick_choices]
    line = usual_line_height(on_page)
    if not asked or not line:
        return kept, replaced, measured
    carried = carry_sections(texts)
    headings = [
        (box.y0, carried[i].section)
        for i, box in find_labels(carried, on_page).items()
        # "2" does not say whose section it is.
        if any(ch.isalpha() for ch in carried[i].section)
    ]
    for field in asked:
        labels = {words(label) for label in field.synonyms}
        for printed, box in on_page:
            if words(printed) not in labels:
                continue
            found = marked_choice(image, box, line, len(field.tick_choices))
            section = _section_at(box, headings)
            if found is None or section is None:
                continue
            measured += 1
            choice = field.tick_choices[found[0]]
            own = section_key(section)
            others = [
                text
                for text in kept
                if section_key(_section_of(text, texts, carried)) == own
                and field in fields_for_label(text.label, [field])
                and _meaning(field, text.value) != _meaning(field, choice)
            ]
            replaced += others
            kept = [text for text in kept if not any(text is o for o in others)]
            kept.append(
                TranscribedText(
                    section=section,
                    label=printed,
                    value=choice,
                    piece=box,
                    value_box=found[1],
                )
            )
    return kept, replaced, measured


def _section_at(row: BBox, headings: Sequence[tuple[float, str]]) -> str | None:
    """The section that the answers just above and just below this row agree on."""
    above = [
        (row.y0 - y, section)
        for y, section in headings
        if row.y0 - _NEAR <= y <= row.y0 + _SAME_ROW
    ]
    below = [
        (y - row.y0, section)
        for y, section in headings
        if row.y0 + _SAME_ROW < y <= row.y0 + _BELOW
    ]
    if not above:
        return None
    section = min(above)[1]
    if below and section_key(min(below)[1]) != section_key(section):
        return None
    return section


def _section_of(
    text: TranscribedText,
    texts: Sequence[TranscribedText],
    carried: Sequence[TranscribedText],
) -> str:
    if text.section.strip():
        return text.section
    return next(
        (
            c.section
            for c in carried
            if (c.piece, c.label, c.value) == (text.piece, text.label, text.value)
        ),
        "",
    )


def _meaning(field: FieldSpec, value: str) -> str:
    known = {words(k): words(v) for k, v in (field.output.value_map or {}).items()}
    return known.get(words(value), words(value))
