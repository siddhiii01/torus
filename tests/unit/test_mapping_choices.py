"""Which reading fills a cell, end to end from saved readings (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.llm_mapper import REASON_CITY_CODE
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild
from torus.validate.lookup import std_codes

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    return (
        load_config()
        .template("deb_v1")
        .model_copy(
            update={
                "leave_empty": [],
                "only_written": False,
                "min_model_confidence": 0.0,
                "client_rules": None,  # tested in test_client_rules.py
            }
        )
    )


def _text(
    label: str, value: str, section: str = "", *, sure: float = 0.9, typed: bool = False
) -> TranscribedText:
    return TranscribedText(
        label=label,
        value=value,
        section=section,
        piece=PIECE,
        model_confidence=sure,
        second_reader_agrees=True if typed else None,
    )


def _row(
    template: TemplateConfig, *pages: tuple[str, list[TranscribedText]]
) -> dict[str, FieldValue]:
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i, person_index=0) for i in range(len(pages))],
        pages=[
            SavedPage(index=i, page_type=kind, texts=texts)
            for i, (kind, texts) in enumerate(pages)
        ],
    )
    return dict(rebuild(saved, template, config_hash="x").rows[0])


def test_a_typed_name_beats_more_handwritten_guesses(template: TemplateConfig) -> None:
    guesses = [
        _text("Name as desired on the card", "SYNTHA MOBEL", sure=1.0),
        _text("Applicant Name", "SYNTHA MOBEL", sure=1.0),
        _text("Applicant's Name", "SINTHA MOBEL", sure=1.0),
    ]
    memo = [_text("Name of the Applicant", "SYNTHA MODEL", sure=0.6, typed=True)]
    row = _row(template, ("application_form", guesses), ("approval_memo", memo))
    assert row["customer_name"].value == "SYNTHA MODEL"
    assert row["customer_name"].status is not FieldStatus.CONFIRMED


def test_a_typed_first_name_is_not_the_whole_name(template: TemplateConfig) -> None:
    texts = [
        _text("Name as desired on the card", "SYNTHA MODEL"),
        _text("First Name", "SYNTHA", typed=True),
    ]
    row = _row(template, ("application_form", texts))
    assert row["customer_name"].value == "SYNTHA MODEL"


def test_a_mobile_under_office_is_the_applicants(template: TemplateConfig) -> None:
    texts = [
        _text("Mobile", "1234567890", "Contact Details"),
        _text("Mobile", "9876543210", "Office"),
    ]
    row = _row(template, ("application_form", texts))
    assert row["mobile_no"].value == "9876543210"
    # Another person's number still is not.
    texts[1] = _text("Mobile", "9876543210", "Spouse")
    assert (
        _row(template, ("application_form", texts))["mobile_no"].value == "1234567890"
    )


def test_std_code_of_the_city_only_beside_a_sound_landline(
    template: TemplateConfig,
) -> None:
    def code(number: str, city: str) -> FieldValue:
        texts = [_text("Tel. No.", number, "Residence"), _text("City", city)]
        return _row(template, ("application_form", texts))["std_code"]

    filled = code("23456789", "Chennai")
    assert (filled.value, filled.status) == ("044", FieldStatus.NEEDS_REVIEW)
    assert filled.reason == REASON_CITY_CODE
    # A city has one code: another one is a misreading, and the note keeps it.
    other = code("011 23456789", "Chennai")
    assert other.value == "044" and "READ AS: 011" in (other.reason or "")
    assert code("23456789", "Smallville").value is None
    assert code("2345678", "Chennai").value is None
    assert set(map(len, std_codes().values())) == {3}


def test_a_number_other_pages_agree_on_replaces_a_near_miss(
    template: TemplateConfig,
) -> None:
    form = ("application_form", [_text("Tel. No.", "23456780", "Residence")])
    bill = ("bank_statement", [_text("Service number", "044 23456789")])
    row = _row(template, form, bill, bill)
    assert row["landline_no"].value == "23456789"
    assert "23456780" in (row["landline_no"].reason or "")
    # One other page is not enough, and a different number is no near miss.
    assert _row(template, form, bill)["landline_no"].value == "23456780"
    other = ("bank_statement", [_text("Service number", "044 28456189")])
    assert _row(template, form, other, other)["landline_no"].value == "23456780"


def test_a_door_number_stands_alone_on_the_first_line(template: TemplateConfig) -> None:
    def row_of(*lines: str) -> list[str | None]:
        texts = [_text(f"Address {n}", line) for n, line in enumerate(lines, 1)]
        row = _row(template, ("application_form", texts))
        return [row[f"address_line{n}"].value for n in (1, 2, 3)]

    def lines(first: str, second: str) -> tuple[str | None, str | None]:
        one, two, _ = row_of(first, second)
        return one, two

    # Number, street, area: each on its own line.
    whole = "No. 12/3A, Sample Street"
    assert row_of(whole, "Test Nagar") == ["No. 12/3A", "Sample Street", "Test Nagar"]
    assert row_of("12b- Sample Street")[:2] == ["12b", "Sample Street"]
    # The last line is taken: nothing is lost, the street joins the second.
    assert row_of(whole, "Test Nagar", "Old Town") == [
        "No. 12/3A",
        "Sample Street, Test Nagar",
        "Old Town",
    ]
    # The street was already on the second line: it is not written twice.
    assert lines("9-A Sample Street", "Sample Street") == ("9-A", "Sample Street")
    for whole in ("5th Main Road", "Sample House", "12/3"):
        assert lines(whole, "Test Nagar") == (whole, "Test Nagar")


def test_an_account_on_a_bill_and_a_card_number_are_other_things(
    template: TemplateConfig,
) -> None:
    bill = [
        _text("Account No.", "123456789"),
        _text("Main card number", "4111 1111 1111 1111"),
        _text("Ration Card No", "4111 1111 1111 1111"),
    ]
    row = _row(template, ("bank_statement", bill))
    assert row["savings_account_no"].value is None
    assert row["ration_card"].value is None
    form = [_text("Account No.", "1234"), _text("-", "12/A/1234567")]
    row = _row(template, ("application_form", form))
    assert row["savings_account_no"].value is None  # noted, not written
    assert "1234" in (row["savings_account_no"].reason or "")
    assert row["ration_card"].value == "12/A/1234567"


def test_two_landlines_behind_one_code(template: TemplateConfig) -> None:
    texts = [_text("Tel. No.", "044 23456789 / 23456780", "Residence")]
    row = _row(template, ("application_form", texts))
    assert (row["std_code"].value, row["landline_no"].value) == ("044", "23456789")


def test_business_type_is_the_written_description(template: TemplateConfig) -> None:
    texts = [
        _text("You are", "Self-employed Business"),
        _text("Nature of Business", "Sample trading"),
        _text("Category", "CREDIT"),
    ]
    longer = [_text("Nature of Business", "Trading of sample goods")]
    row = _row(template, ("application_form", texts), ("verification_report", longer))
    assert row["business_type"].value == "Trading of sample goods"
    assert row["business_category"].value is None


def test_one_mobile_misread_is_not_two_mobiles(template: TemplateConfig) -> None:
    def number(*texts: TranscribedText) -> str | None:
        return _row(template, ("application_form", list(texts)))["mobile_no"].value

    twice = _text("Mobile", "9876543210", "Office").model_copy(
        update={"second_look": "same"}
    )
    assert number(_text("Mobile", "919876543270", sure=1.0), twice) == "9876543210"
    # Two different numbers: the applicant's own section keeps the first place.
    assert number(_text("Mobile", "9123456780"), twice) == "9123456780"
