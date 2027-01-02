"""Values that cannot be an answer to their column are left out. Invented data."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, TranscribedText
from torus.core.protocols import Row
from torus.mapping.rows import PageOwner
from torus.service.readings import (
    SavedPage,
    SavedReadings,
    asking_template,
    build_result,
    observe_saved,
)

TEMPLATE = asking_template(load_config().template("deb_v1"))
Answer = tuple[str, str, str, str | None, float]
NAME: Answer = ("Applicant", "Applicant Name", "ASHA TEST", "customer_name", 0.99)


def _rows(*pages: tuple[str, list[Answer]], stem: str = "synthetic") -> list[Row]:
    saved = SavedReadings(
        file_stem=stem,
        document_id="d",
        template_id=TEMPLATE.id,
        page_count=len(pages),
        owners=[PageOwner(page_index=i, person_index=None) for i in range(len(pages))],
        pages=[
            SavedPage(
                index=i,
                page_type=kind,
                texts=[
                    TranscribedText(
                        section=section,
                        label=label,
                        value=value,
                        asked_field=field,
                        model_confidence=sure,
                        piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                    )
                    for section, label, value, field, sure in answers
                ],
            )
            for i, (kind, answers) in enumerate(pages)
        ],
        asked=True,
    )
    observed = observe_saved(saved, TEMPLATE)
    return build_result(saved, observed, TEMPLATE, None, config_hash="x").rows


@pytest.mark.parametrize(
    ("section", "label", "value", "field", "used"),
    [
        ("Liabilities", "Total", "615001", "address_pincode", None),
        ("Home", "PIN Code", "600001", "address_pincode", "600001"),
        ("2. CBS No.", "", "9000000001", None, None),
        ("Home", "Mobile No", "9000000001", "mobile_no", "9000000001"),
        ("Ph:", "", "9000000001", "mobile_no", "9000000001"),
        ("Home", "Airtel number", "9000000001", "mobile_no", "9000000001"),
        ("Papers", "Date of Document(s)", "14/6/1970", "dob", None),
        ("Applicant", "Date of Birth", "01021980", "dob", "01/02/1980"),
        ("Applicant", "D.O.B.", "1.2.80", "dob", "01/02/80"),
        ("Notes", "CIN No", "123456789", "cin", None),
        ("Applicant", "STD Code", "82-25", "std_code", None),
        ("Card", "Member since", "03/10/70", "dob", None),
        ("Applicant", "Address", "D. No.:", "address_line1", None),
        ("Applicant", "Licence", "9000000001", "dl_no", None),
        ("School", "Certificate No", "ABC 1234567", "voter_id", None),
        ("Applicant", "PAN", "Hill Road", "pan", None),
        ("Card", "Card Number", "4000 1234 5678 0000", "savings_account_no", None),
        ("Applicant", "STD Code", "044", "std_code", "044"),
    ],
)
def test_the_words_beside_a_number_say_what_it_is(
    section: str, label: str, value: str, field: str | None, used: str | None
) -> None:
    row = _rows(("application_form", [NAME, (section, label, value, field, 0.95)]))[0]
    keys = {"615001": "address_pincode", "9000000001": "mobile_no"}
    assert row[field or keys[value]].value == used


def test_a_relative_or_the_own_name_is_no_address() -> None:
    row = _rows(
        (
            "application_form",
            [
                NAME,
                ("Home", "Address", "N/o Ravi", "address_line1", 0.97),
                ("Home", "City", "ASHA - TEST", "address_city", 0.96),
            ],
        )
    )[0]
    assert row["address_line1"].value is None
    assert row["address_city"].value is None


def test_printed_words_offered_for_a_number_are_no_address() -> None:
    answers: list[Answer] = [
        NAME,
        ("4", "PERMANENT ADDRESS", "Office Copy", "address_line1", 1.0),
        ("5", "TELEPHONE NO.", "Office Copy", "landline_no", 1.0),
    ]
    assert _rows(("application_form", answers))[0]["address_line1"].value is None


def test_a_numbered_printed_list_is_no_facility() -> None:
    lines = ["Bills sent out", "Claims not accepted", "Work not yet done"]
    listed: list[Answer] = [
        ("Nature of facility", str(n), text, "nature_of_facility_docs", 1.0)
        for n, text in enumerate(lines, start=1)
    ]
    row = _rows(("application_form", [NAME, *listed]))[0]
    assert row["nature_of_facility_docs"].value not in lines


def test_a_misleading_label_loses_to_the_name_on_most_pages() -> None:
    def page(kind: str, label: str, name: str, sure: float) -> tuple[str, list[Answer]]:
        return kind, [("", label, name, "customer_name", sure)]

    rows = _rows(
        page("sanction_letter", "Name & Address of the borrower", "ASHA TEST", 1.0),
        page("promissory_note", "Signed", "ASHA TESL", 0.7),
        page("loan_agreement", "Between", "ASHA TEST", 0.9),
        page("verification_report", "Name of the Account", "Ravi Kumar", 0.64),
    )
    assert rows[0]["customer_name"].value == "ASHA TEST"


def test_the_date_on_the_sanction_paper_needs_a_second_page() -> None:
    def dates(other: str) -> object:
        return _rows(
            ("sanction_letter", [NAME, ("", "Date", "14.06.2010", None, 1.0)]),
            ("loan_agreement", [("", "Signed on", other, None, 1.0)]),
        )[0]["sanction_date"].value

    assert dates("14/6/10") == "14/06/2010"
    assert dates("20/9/11") != "14/06/2010"


def test_the_same_home_read_twice_is_one_row_but_another_street_is_not() -> None:
    def rows(door: str, street: str) -> int:
        home = [
            ("Current Residence", "Address 1", "B-90", "address_line1", 0.9),
            (
                "Current Residence",
                "Address 2",
                "BLOCK C, HILL ROAD",
                "address_line2",
                0.9,
            ),
            ("Current Residence", "PIN Code", "600001", "address_pincode", 1.0),
            ("Parent's Residence", "Address 1", door, "address_line1", 0.9),
            (
                "Parent's Residence",
                "Address 2",
                street,
                "address_line2",
                0.6,
            ),
            ("Parent's Residence", "PIN Code", "600001", "address_pincode", 1.0),
        ]
        return len(_rows(("application_form", [NAME, *home])))

    assert rows("B-09", "BL0CK C, HJLL ROAO") == 1
    assert rows("17", "GREEN STREET") == 2


def test_a_typed_address_fills_the_lines_beside_a_landmark() -> None:
    typed = "12 BLOCK C HILL ROAD, CHENNAI, 600001"
    row = _rows(
        ("application_form", [NAME]),
        (
            "verification_report",
            [
                ("Home", "Residence Address", typed, key, 1.0)
                for key in ("address_line1", "address_line2", "address_line3")
            ]
            + [("Home", "Land Mark", "NEAR LAKE", "address_line3", 1.0)],
        ),
    )[0]
    assert row["address_line1"].value == "12"
    assert row["address_line2"].value == "BLOCK C HILL ROAD"
    assert row["address_line3"].value == "NEAR LAKE"
