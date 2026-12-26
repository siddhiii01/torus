"""Synthetic tests for combining OCR words with OpenCV layout regions."""

from __future__ import annotations

from torus.config.schemas import FieldSpec, LabelAnchorConfig
from torus.core.models import BBox, Region
from torus.core.types import Charset, FieldType, RegionKind
from torus.layout.hybrid import build_localization_candidates
from torus.layout.word_matching import match_label_words
from torus.readers.classic.common import OcrWord


def _field() -> FieldSpec:
    return FieldSpec(
        key="mobile_no",
        excel_header="Mobile Number",
        description="Synthetic phone field.",
        type=FieldType.PHONE_IN,
        charset=Charset.DIGITS,
        synonyms=["Mobile No"],
    )


def _words() -> list[OcrWord]:
    return [
        OcrWord("Mobile", BBox(x0=0.1, y0=0.2, x1=0.18, y1=0.24), line=1),
        OcrWord("No", BBox(x0=0.19, y0=0.2, x1=0.24, y1=0.24), line=1),
        OcrWord("12345", BBox(x0=0.32, y0=0.2, x1=0.52, y1=0.24), line=1),
    ]


def _regions() -> list[Region]:
    return [
        Region(
            id="label",
            page_index=0,
            bbox=BBox(x0=0.1, y0=0.2, x1=0.25, y1=0.24),
            kind=RegionKind.TEXT_LINE,
        ),
        Region(
            id="value",
            page_index=0,
            bbox=BBox(x0=0.3, y0=0.19, x1=0.6, y1=0.25),
            kind=RegionKind.FIELD_VALUE,
        ),
    ]


def test_candidate_requires_exact_word_match_and_classic_layout() -> None:
    field = _field()
    words = _words()
    matches = match_label_words(
        words,
        [field],
        fuzzy_threshold=0.88,
        max_candidates=3,
    )

    candidates = build_localization_candidates(
        matches,
        words,
        [field],
        _regions(),
        page_index=0,
        config=LabelAnchorConfig(),
        layout_sources=("classic",),
        label_region_iou_min=0.3,
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.field_key == "mobile_no"
    assert candidate.field_label == "Mobile No"
    assert candidate.word_match_method == "matched_exact"
    assert candidate.open_cv_agreement is True
    assert candidate.value == "12345"


def test_missing_layout_agreement_blocks_candidate_but_empty_word_value_is_kept() -> (
    None
):
    field = _field()
    words = _words()
    matches = match_label_words(
        words,
        [field],
        fuzzy_threshold=0.88,
        max_candidates=3,
    )

    assert (
        build_localization_candidates(
            matches,
            words,
            [field],
            _regions(),
            page_index=0,
            config=LabelAnchorConfig(),
            layout_sources=("pdf_text",),
            label_region_iou_min=0.3,
        )
        == []
    )

    no_value_words = [word for word in words if word.text != "12345"]
    empty_value_candidates = build_localization_candidates(
        matches,
        no_value_words,
        [field],
        _regions(),
        page_index=0,
        config=LabelAnchorConfig(),
        layout_sources=("classic",),
        label_region_iou_min=0.3,
    )
    assert len(empty_value_candidates) == 1
    assert empty_value_candidates[0].value == ""


def test_duplicate_labels_remain_distinct_candidates() -> None:
    field = _field()
    words = [
        *_words(),
        OcrWord("Mobile", BBox(x0=0.1, y0=0.5, x1=0.18, y1=0.54), line=2),
        OcrWord("No", BBox(x0=0.19, y0=0.5, x1=0.24, y1=0.54), line=2),
        OcrWord("67890", BBox(x0=0.32, y0=0.5, x1=0.52, y1=0.54), line=2),
    ]
    regions = [
        *_regions(),
        Region(
            id="label-2",
            page_index=0,
            bbox=BBox(x0=0.1, y0=0.5, x1=0.25, y1=0.54),
            kind=RegionKind.TEXT_LINE,
        ),
        Region(
            id="value-2",
            page_index=0,
            bbox=BBox(x0=0.3, y0=0.49, x1=0.6, y1=0.55),
            kind=RegionKind.FIELD_VALUE,
        ),
    ]
    matches = match_label_words(
        words,
        [field],
        fuzzy_threshold=0.88,
        max_candidates=3,
    )

    candidates = build_localization_candidates(
        matches,
        words,
        [field],
        regions,
        page_index=0,
        config=LabelAnchorConfig(),
        layout_sources=("classic",),
        label_region_iou_min=0.3,
    )

    assert len(candidates) == 2
    assert {candidate.value for candidate in candidates} == {"12345", "67890"}


def test_comb_row_is_supported_as_an_opencv_value_region() -> None:
    field = _field()
    words = _words()
    matches = match_label_words(
        words,
        [field],
        fuzzy_threshold=0.88,
        max_candidates=3,
    )
    regions = [
        _regions()[0],
        Region(
            id="comb-row",
            page_index=0,
            bbox=BBox(x0=0.3, y0=0.19, x1=0.6, y1=0.25),
            kind=RegionKind.COMB,
        ),
    ]

    candidates = build_localization_candidates(
        matches,
        words,
        [field],
        regions,
        page_index=0,
        config=LabelAnchorConfig(),
        layout_sources=("comb",),
        label_region_iou_min=0.3,
    )

    assert len(candidates) == 1
    assert candidates[0].value == "12345"
