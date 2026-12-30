"""Text of an Indian script written in English letters, for columns kept in English.

An answer printed in English is always used first (see ``llm_mapper``). Only when
the paper has none is the other one written over, letter by letter: the sounds are
kept, nothing is translated. The nine scripts share one layout in Unicode, so one
table serves them all. The result is a spelling by sound, so it always stays for a
person to check, beside the text as it was read.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from torus.config.schemas import TemplateConfig
from torus.core.models import ValidationContext
from torus.core.types import FieldType
from torus.mapping.rows import FieldObservation
from torus.validate.registry import run_validators

OTHER_SCRIPT = re.compile(r"[\u0900-\u0d7f]")
NOTE_BY_SOUND = "NO ENGLISH TEXT FOUND: WRITTEN IN ENGLISH LETTERS BY SOUND"

_FIRST, _SIZE = 0x0900, 0x80
_SOUTH_OR_ODIA = 0x0B00  # from here on a final "a" is spoken
_MALAYALAM = 0x0D00
_NUKTA, _VIRAMA = 0x3C, 0x4D
_NASALS = frozenset({0x01, 0x02, 0x70})
_WORDY = frozenset({FieldType.NAME, FieldType.ADDRESS, FieldType.TEXT})


def _table(first: int, sounds: str) -> dict[int, str]:
    return {
        first + number: sound
        for number, sound in enumerate(sounds.split())
        if sound != "."
    }


_VOWELS = _table(0x05, "a a i i u u ri . e e e ai o o o au")
_CONSONANTS = _table(
    0x15,
    "k kh g gh ng ch chh j jh n t th d dh n t th d dh n n p ph b bh m y r r l l zh "
    "v sh sh s h",
)
_CONSONANTS |= {0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y"}
_SIGNS = _table(0x3E, "a i i u u ri . e e e ai o o o au")
_WITH_DOT = {"d": "r", "dh": "rh", "ph": "f", "j": "z"}
_FINAL_LETTERS = _table(0x7A, "n n r l l k")  # Malayalam letters without a vowel
_KHANDA_TA = 0x4E


def in_english_letters(text: str) -> str:
    """Every word of an Indian script spelt by its sounds; other text unchanged."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[\u0900-\u0d7f]+", lambda word: _word(word[0]), text)


def _word(word: str) -> str:
    out: list[str] = []
    open_vowel = False  # the last consonant still carries its own "a"
    for index, char in enumerate(word):
        block, offset = divmod(ord(char) - _FIRST, _SIZE)
        start = _FIRST + block * _SIZE
        if offset == _NUKTA and out:
            out[-1] = _WITH_DOT.get(out[-1], out[-1])
            continue
        if open_vowel and offset != _VIRAMA and offset not in _SIGNS:
            out.append("a")
        open_vowel = False
        if start == _MALAYALAM and offset in _FINAL_LETTERS:
            out.append(_FINAL_LETTERS[offset])
        elif offset in _CONSONANTS:
            out.append(_CONSONANTS[offset])
            open_vowel = True
        elif offset in _VOWELS:
            out.append(_VOWELS[offset])
        elif offset in _SIGNS:
            out.append(_SIGNS[offset])
        elif offset in _NASALS:
            last = index == len(word) - 1
            out.append("m" if last and start >= _SOUTH_OR_ODIA else "n")
        elif 0x66 <= offset <= 0x6F:
            out.append(str(offset - 0x66))
        elif offset == _KHANDA_TA and start < _SOUTH_OR_ODIA:
            out.append("t")
    spoken = ord(word[-1]) >= _SOUTH_OR_ODIA
    if open_vowel and (spoken or len(out) == 1):
        out.append("a")
    spelt = "".join(out)
    return spelt[:1].upper() + spelt[1:]


def in_english(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Names, addresses and other words in English letters, marked as such."""
    result: list[FieldObservation] = []
    for item in observations:
        spec = template.field(item.column_key)
        if spec is None or not OTHER_SCRIPT.search(item.text):
            result.append(item)
            continue
        if spec.type not in _WORDY:
            result.append(item)
            continue
        text = in_english_letters(item.text)
        context = ValidationContext(
            column_key=spec.key,
            document_id="",
            page_types=(item.page_type,) if item.page_type else (),
        )
        result.append(
            item.model_copy(
                update={
                    "text": text,
                    "written_as": item.text,
                    "validator_results": run_validators(spec.validators, text, context),
                    "second_reader_agrees": None,
                }
            )
        )
    return result
