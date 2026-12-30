"""Answers other text on the paper speaks against (synthetic values)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.readers.general_vlm.transcription import build_transcription_messages
from torus.service.readings import SavedPage, SavedReadings, rebuild
from torus.service.second_look import TITLE_DIFFERS, find_doubts

# Tests the choice between answers; test_only_written.py has the strict setting.
TEMPLATE = (
    load_config()
    .template("deb_v1")
    .model_copy(update={"only_written": False, "min_model_confidence": 0.0})
)
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)


def _text(section: str, label: str, value: str, **more: Any) -> TranscribedText:
    return TranscribedText(
        section=section,
        label=label,
        value=value,
        piece=PIECE,
        model_confidence=1.0,
        **more,
    )


def _pages(*pages: tuple[str, list[TranscribedText]]) -> list[SavedPage]:
    return [
        SavedPage(index=i, page_type=kind, texts=texts)
        for i, (kind, texts) in enumerate(pages)
    ]


def _cell(key: str, *pages: tuple[str, list[TranscribedText]]) -> Any:
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
        pages=_pages(*pages),
    )
    return rebuild(saved, TEMPLATE, config_hash="x", by_rule=True).rows[0][key]


def _asked_for_title(*texts: TranscribedText) -> list[str]:
    found = find_doubts(_pages(("application_form", list(texts))), TEMPLATE, below=0.9)
    return [
        d.text.value
        for group in found.values()
        for d in group
        if TITLE_DIFFERS in d.reasons
    ]


@pytest.mark.parametrize(
    ("title", "gender", "doubted"),
    [
        ("Mr.", "F", True),
        ("Mrs.", "Male", True),
        ("Smt", "M", True),
        ("Mr.", "M", False),
        ("Ms.", "Female", False),
        ("Dr.", "F", False),
    ],
)
def test_a_gender_must_fit_the_title(title: str, gender: str, doubted: bool) -> None:
    texts = [_text("Applicant", "Title", title), _text("Applicant", "Gender", gender)]
    assert _asked_for_title(*texts) == ([gender] if doubted else [])
    cell = _cell("gender", ("application_form", texts))
    assert cell.value  # a doubt never empties or flips the cell by itself
    assert cell.status is not FieldStatus.CONFIRMED
    assert ("CONFLICT: the title there is" in (cell.reason or "")) is doubted


def test_the_title_of_another_section_says_nothing() -> None:
    assert not _asked_for_title(
        _text("Personal Details", "Title", "Mr."),
        _text("Personal Details", "Gender", "M"),
        _text("Add-on Card", "Gender", "F"),
    )


def test_two_titles_in_one_section_say_nothing() -> None:
    assert not _asked_for_title(
        _text("Details", "Title", "Mr."),
        _text("Details", "Title", "Mrs."),
        _text("Details", "Gender", "F"),
    )


def test_a_closer_reading_that_fits_the_title_wins() -> None:
    texts = [
        _text("Applicant", "Title", "Mr."),
        _text("Applicant", "Gender", "F", second_look="doubted"),
        _text("Applicant", "Gender", "M", second_look="changed"),
    ]
    cell = _cell("gender", ("application_form", texts))
    assert cell.value == "Male"
    assert "CONFLICT" not in (cell.reason or "")


@pytest.mark.parametrize(
    ("on_card", "stranger"), [("OTHERA PERSONEL", True), ("SYNTHA MODEI", False)]
)
def test_an_identity_card_in_another_name_is_marked(
    on_card: str, stranger: bool
) -> None:
    form = [_text("Personal Details", "Applicant Name", "SYNTHA MODEL")]
    card = [_text("", "Name", on_card), _text("", "Sex", "M")]
    cell = _cell("gender", ("application_form", form), ("id_card", card))
    assert ("the card is in the name of" in (cell.reason or "")) is stranger


def test_the_prompt_asks_for_the_marked_box_and_the_heading_words() -> None:
    prompt = build_transcription_messages(close_ups=False)[0]["content"]
    assert "not only its number" in prompt
    assert "never name a section yourself" in prompt
    assert "return M" not in prompt  # an example value pulls answers towards it


def test_the_title_check_needs_a_column_of_the_template() -> None:
    raw = TEMPLATE.model_dump()
    raw["title_check"]["field"] = "nothing_like_this"
    with pytest.raises(ValidationError):
        TemplateConfig.model_validate(raw)


def _rows(*pages: tuple[str, list[TranscribedText]]) -> list[dict[str, Any]]:
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
        pages=_pages(*pages),
    )
    return [dict(r) for r in rebuild(saved, TEMPLATE, config_hash="x").rows]


HOME = [
    _text("Current Residence", "Address 1", "12 SAMPLE ROAD"),
    _text("Current Residence", "City", "TESTPUR"),
    _text("Current Residence", "PIN Code", "560001"),
]
WORK = [
    _text("Company Details", "Company Name", "SYNTHA WORKS LTD"),
    _text("Company Details", "Designation", "CLERK"),
    _text("Address Details", "Address 1", "99 OTHER STREET"),
    _text("Address Details", "City", "TESTPUR"),
    _text("Address Details", "PIN Code", "560099"),
]


def test_an_address_after_the_company_name_is_the_workplace() -> None:
    rows = _rows(("application_form", HOME), ("application_form", WORK))
    assert [r["address_type"].value for r in rows] == ["H", "W"]
    assert [r["address_pincode"].value for r in rows] == ["560001", "560099"]


def test_a_firms_own_form_keeps_its_address() -> None:
    rows = _rows(("application_form", WORK))
    assert len(rows) == 1
    assert rows[0]["address_pincode"].value == "560099"


def test_a_date_read_on_more_pages_wins_however_it_is_written() -> None:
    once = [
        _text("Applicant", "DOB", "14-3-1979"),
        _text("Tele-verification", "DOB", "14-3-1979"),
    ]
    short = [_text("Applicant", "DOB", "14/3/72")]
    whole = [_text("Applicant", "D.O.B.", "14/03/1972")]
    pages = [("verification_report", t) for t in (once, short, whole)]
    assert _cell("dob", *pages).value == "14/03/1972"


def test_a_date_that_is_none_is_not_written() -> None:
    page = ("verification_report", [_text("Applicant", "DOB", "2752020")])
    assert _cell("dob", page).value is None


def test_a_call_time_is_no_phone_number() -> None:
    log = [_text("Call Log", "Residence (Date and Time)", "27.5.20.2020")]
    assert _cell("landline_no", ("verification_report", log)).value is None


def test_an_unsure_answer_from_a_nearly_empty_page_is_not_used() -> None:
    def email(sure: float, quality: float) -> Any:
        text = _text("", "Email Address", "a.model@example.com").model_copy(
            update={"model_confidence": sure}
        )
        page = SavedPage(
            index=0, page_type="application_form", quality=quality, texts=[text]
        )
        saved = SavedReadings(
            file_stem="scan",
            document_id="doc",
            template_id="deb_v1",
            page_count=1,
            owners=[PageOwner(page_index=0)],
            pages=[page],
        )
        return rebuild(saved, TEMPLATE, config_hash="x").rows[0]["email_id"].value

    assert email(0.02, 0.5) is None
    assert email(0.95, 0.5) == "a.model@example.com"
    assert email(0.02, 1.0) == "a.model@example.com"
