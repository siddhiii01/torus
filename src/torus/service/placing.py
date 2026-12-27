"""Where on the page each transcribed answer is, from words read on this machine.

The vision model returns text without positions, so its evidence is a whole strip.
Tesseract returns words with positions. When its words spell the model's answer,
beside the right label, the evidence becomes those words' box, and a second,
independent reader has seen the value. When they do not, the strip stays: a box
is never guessed. Handwriting is often not found, which is expected.
"""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image

from torus.core.errors import ReaderError
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    FieldLocalization,
    ReadHint,
    Region,
    TranscribedText,
)
from torus.core.types import RegionKind
from torus.output.page_images import EXACT, Word, WordFinder, locate_value
from torus.readers.general_vlm.transcription import compact_text, section_key


def local_word_finder() -> WordFinder | None:
    """Printed words with positions from Tesseract on this machine, if installed."""
    from torus.readers.tesseract.printed import PrintedReader

    try:
        reader = PrintedReader()
    except ReaderError:
        return None
    whole = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)

    def find(image: Image.Image) -> list[Word]:
        region = Region(id="page", page_index=0, bbox=whole, kind=RegionKind.TABLE_CELL)
        return [(w.text, w.bbox) for w in reader.read_words(image, region, ReadHint())]

    return find


def place_texts(
    texts: Sequence[TranscribedText], words: Sequence[Word]
) -> list[TranscribedText]:
    """The same answers with a box, and whether both readers read the same."""
    return [_place(text, words) for text in texts]


def _place(text: TranscribedText, words: Sequence[Word]) -> TranscribedText:
    how, box = locate_value(
        FieldLocalization(
            field_key="text",
            field_label=text.label or "(no label)",
            section_id=section_key(text.section),
            page_index=0,
            label_bbox=text.piece,
            value_bbox=text.piece,
            value=text.value,
            method=TRANSCRIPTION_METHOD,
        ),
        words,
    )
    if how != EXACT:
        return text
    inside = "".join(
        word
        for word, place in words
        if box.x0 <= (place.x0 + place.x1) / 2 <= box.x1
        and box.y0 <= (place.y0 + place.y1) / 2 <= box.y1
    )
    return text.model_copy(
        update={
            "value_box": box,
            "second_reader_agrees": compact_text(inside) == compact_text(text.value),
        }
    )
