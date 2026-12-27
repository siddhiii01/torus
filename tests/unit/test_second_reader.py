"""Exact places and a second opinion from local OCR; confirmation stays opt-in."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.output.page_images import Word
from torus.service.confirm import RULE_CONFIRMED
from torus.service.placing import place_texts
from torus.service.readings import SavedPage, SavedReadings, rebuild

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.5)
VALUE_BOX = BBox(x0=0.4, y0=0.1, x1=0.5, y1=0.12)


def _word(text: str, x0: float, y0: float) -> Word:
    return text, BBox(x0=x0, y0=y0, x1=x0 + 0.1, y1=y0 + 0.02)


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    return load_config().template("deb_v1")


def _text(label: str, value: str) -> TranscribedText:
    return TranscribedText(label=label, value=value, piece=PIECE)


def test_same_reading_gives_the_exact_box() -> None:
    words = [_word("Passport", 0.1, 0.1), _word("K1234567", 0.4, 0.1)]
    placed = place_texts([_text("Passport", "K 1234567")], words)[0]
    assert placed.second_reader_agrees is True
    assert placed.value_box is not None and placed.value_box.x0 == 0.4
    assert placed.value == "K 1234567"  # the model's text is never edited


def test_a_close_but_different_reading_is_a_disagreement() -> None:
    words = [_word("Passport", 0.1, 0.1), _word("K1234561", 0.4, 0.1)]
    placed = place_texts([_text("Passport", "K1234567")], words)[0]
    assert placed.second_reader_agrees is False and placed.value_box is not None


def test_a_value_not_found_keeps_its_strip_and_no_opinion() -> None:
    words = [_word("Passport", 0.1, 0.1), _word("scribble", 0.4, 0.1)]
    text = _text("Passport", "K1234567")
    assert place_texts([text], words) == [text]


def _saved(*pages: list[TranscribedText], page_type: str = "application_form"):  # type: ignore[no-untyped-def]
    return SavedReadings(
        file_stem="scan",
        document_id="d",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i, person_index=0) for i in range(len(pages))],
        pages=[
            SavedPage(index=i, page_type=page_type, texts=texts)
            for i, texts in enumerate(pages)
        ],
    )


def _agreed(label: str, value: str, agrees: bool | None = True) -> TranscribedText:
    return _text(label, value).model_copy(
        update={"value_box": VALUE_BOX, "second_reader_agrees": agrees}
    )


def _status(template: TemplateConfig, saved: SavedReadings, key: str, rule: bool):  # type: ignore[no-untyped-def]
    row = rebuild(saved, template, config_hash="c", by_rule=rule).rows[0]
    return row[key].status


def test_evidence_is_the_value_box(template: TemplateConfig) -> None:
    saved = _saved([_agreed("Passport No", "K1234567")])
    value = rebuild(saved, template, config_hash="c").rows[0]["passport"]
    assert value.evidence[0].bbox == VALUE_BOX


def test_nothing_is_confirmed_unless_the_rule_is_turned_on(
    template: TemplateConfig,
) -> None:
    text = _agreed("Passport No", "K1234567")
    saved = _saved([text], [text])
    assert _status(template, saved, "passport", False) is FieldStatus.NEEDS_REVIEW
    assert _status(template, saved, "passport", True) is FieldStatus.CONFIRMED
    value = rebuild(saved, template, config_hash="c", by_rule=True).rows[0]["passport"]
    assert RULE_CONFIRMED in (value.reason or "")


@pytest.mark.parametrize(
    "pages",
    [
        [[("K1234567", None)], [("K1234567", None)]],  # one reader only
        [[("K1234567", False)], [("K1234567", False)]],  # readers differ
        [[("K1234567", True)], [("K1234561", True)]],  # pages differ
        [[("K12", True)], [("K12", True)]],  # fails its check
    ],
)
def test_the_rule_refuses_anything_less(
    template: TemplateConfig, pages: list[list[tuple[str, bool | None]]]
) -> None:
    saved = _saved(*[[_agreed("Passport No", v, a) for v, a in page] for page in pages])
    assert _status(template, saved, "passport", True) is FieldStatus.NEEDS_REVIEW


def test_the_rule_refuses_an_unexpected_page_type(template: TemplateConfig) -> None:
    text = _agreed("Passport No", "K1234567")
    saved = _saved([text], [text], page_type="other")
    assert _status(template, saved, "passport", True) is FieldStatus.NEEDS_REVIEW
