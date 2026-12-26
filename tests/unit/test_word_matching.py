"""Synthetic tests for deterministic word-based field localization."""

from __future__ import annotations

from torus.config.schemas import FieldSpec
from torus.core.models import BBox
from torus.core.types import Charset, FieldType
from torus.layout.word_matching import (
    match_label_words,
    normalize_label,
    words_within_box,
)
from torus.readers.classic.common import OcrWord


def _field(*, synonyms: list[str] | None = None) -> FieldSpec:
    return FieldSpec(
        key="person_name",
        excel_header="Person name",
        description="Synthetic person name.",
        type=FieldType.NAME,
        charset=Charset.LETTERS,
        synonyms=synonyms or ["Full Name", "Name"],
    )


def _word(
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    line: int = 0,
) -> OcrWord:
    return OcrWord(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        line=line,
    )


def test_normalization_handles_unicode_case_punctuation_and_spacing() -> None:
    assert normalize_label("  ＦＵＬＬ—Name:  ") == "full name"


def test_label_match_joins_split_words_on_the_same_line() -> None:
    matches = match_label_words(
        [
            _word("Full", 0.1, 0.2, 0.2, 0.24),
            _word("Name:", 0.21, 0.2, 0.34, 0.24),
        ],
        [_field()],
        fuzzy_threshold=0.9,
        max_candidates=3,
    )

    assert len(matches) == 1
    assert matches[0].field_key == "person_name"
    assert matches[0].method == "matched_exact"
    assert matches[0].bbox == BBox(x0=0.1, y0=0.2, x1=0.34, y1=0.24)


def test_duplicate_labels_remain_distinct_candidates() -> None:
    matches = match_label_words(
        [
            _word("Name", 0.1, 0.1, 0.2, 0.14, line=0),
            _word("Name", 0.6, 0.7, 0.7, 0.74, line=1),
        ],
        [_field()],
        fuzzy_threshold=0.9,
        max_candidates=3,
    )

    assert len(matches) == 2
    assert {match.method for match in matches} == {"matched_exact"}
    assert {match.bbox.y0 for match in matches} == {0.1, 0.7}


def test_configured_confusion_map_allows_only_thresholded_fuzzy_match() -> None:
    cases = (
        ("M0bile", "Mobile", {"0": ["o"]}),
        ("ID", "1D", {"i": ["1"]}),
    )

    for observed, expected, confusion_map in cases:
        matches = match_label_words(
            [_word(observed, 0.1, 0.2, 0.35, 0.24)],
            [_field(synonyms=[expected])],
            fuzzy_threshold=0.9,
            confusion_map=confusion_map,
            max_candidates=3,
        )

        assert len(matches) == 1
        assert matches[0].method == "matched_fuzzy"


def test_low_similarity_is_not_accepted() -> None:
    matches = match_label_words(
        [_word("Totally unrelated", 0.1, 0.2, 0.4, 0.24)],
        [_field()],
        fuzzy_threshold=0.9,
        max_candidates=3,
    )

    assert matches == []


def test_missing_label_returns_no_match() -> None:
    matches = match_label_words(
        [_word("Unrelated", 0.1, 0.2, 0.35, 0.24)],
        [_field()],
        fuzzy_threshold=0.9,
        max_candidates=3,
    )

    assert matches == []


def test_rotated_page_words_match_using_their_transformed_boxes() -> None:
    rotated = _word("Full Name", 0.76, 0.1, 0.8, 0.34)
    matches = match_label_words(
        [rotated],
        [_field(synonyms=["Full Name"])],
        fuzzy_threshold=0.9,
        max_candidates=3,
    )

    assert len(matches) == 1
    assert matches[0].method == "matched_exact"
    assert matches[0].bbox == rotated.bbox


def test_value_words_are_gathered_inside_box_in_reading_order() -> None:
    words = [
        _word("later", 0.4, 0.3, 0.5, 0.34, line=1),
        _word("first", 0.2, 0.3, 0.3, 0.34, line=1),
        _word("outside", 0.8, 0.3, 0.9, 0.34, line=1),
    ]

    assert words_within_box(words, BBox(x0=0.1, y0=0.25, x1=0.7, y1=0.4)) == [
        "first",
        "later",
    ]
