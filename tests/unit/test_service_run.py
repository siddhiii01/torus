"""Unit tests for run-stage routing decisions."""

from __future__ import annotations

from torus.config import load_config
from torus.config.schemas import FieldSpec
from torus.core.models import BBox, Reading
from torus.core.types import Charset, FieldType
from torus.layout.word_matching import match_label_words
from torus.readers.classic.common import OcrWord
from torus.service.run import (
    _has_three_source_agreement,
    _layout_config_for_fields,
    _word_match_page_type,
)


def test_checkbox_detector_is_disabled_without_checkbox_fields() -> None:
    config = load_config()
    template = config.template("deb_v1")

    layout = _layout_config_for_fields(config.pipeline.layout, template.scored_fields())

    assert layout.checkbox.enabled is False
    assert config.pipeline.layout.checkbox.enabled is True


def test_checkbox_detector_is_kept_when_a_checkbox_field_is_routed() -> None:
    config = load_config()
    template = config.template("deb_v1")
    field = template.scored_fields()[0].model_copy(update={"type": FieldType.CHECKBOX})

    layout = _layout_config_for_fields(config.pipeline.layout, [field])

    assert layout.checkbox.enabled is True


def test_three_source_agreement_requires_saved_words_vlm_and_ocr() -> None:
    readings = [
        Reading(
            region_id="synthetic",
            reader_name="local_vlm",
            reader_version="test",
            text="A123",
        ),
        Reading(
            region_id="synthetic",
            reader_name="tesseract_printed",
            reader_version="test",
            text="A123",
        ),
    ]
    families = {"local_vlm": "general_vlm", "tesseract_printed": "tesseract"}

    assert _has_three_source_agreement(
        voted_text="A123",
        saved_words="A123",
        readings=readings,
        families=families,
    )
    assert not _has_three_source_agreement(
        voted_text="A123",
        saved_words="A128",
        readings=readings,
        families=families,
    )
    readings[1] = readings[1].model_copy(update={"text": "A128"})
    assert not _has_three_source_agreement(
        voted_text="A123",
        saved_words="A123",
        readings=readings,
        families=families,
    )


def test_all_field_scans_do_not_reapply_page_type_filter_to_word_labels() -> None:
    field = FieldSpec(
        key="person_name",
        excel_header="Person name",
        description="Synthetic person name.",
        type=FieldType.NAME,
        charset=Charset.LETTERS,
        look_in=["application_page"],
    )
    word = OcrWord(
        text="Person name",
        bbox=BBox(x0=0.1, y0=0.2, x1=0.3, y1=0.24),
    )
    fallback_matches = match_label_words(
        [word],
        [field],
        fuzzy_threshold=0.9,
        page_type=_word_match_page_type(
            "unclassified_page",
            scan_all_fields=True,
        ),
    )
    normal_matches = match_label_words(
        [word],
        [field],
        fuzzy_threshold=0.9,
        page_type=_word_match_page_type(
            "unclassified_page",
            scan_all_fields=False,
        ),
    )

    assert len(fallback_matches) == 1
    assert normal_matches == []
