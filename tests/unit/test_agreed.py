"""Values another paper bears out, and words that are not a value. Invented data."""

from __future__ import annotations

import pytest

from tests.unit.test_misfits import Answer
from tests.unit.test_proof import _name, _row

FORM = ("application_form", [_name("ASHA TESTAMMA")])
LETTER: Answer = ("Date", "", "05.03.2012.", "sanction_date", 1.0)
LATER: Answer = ("", "Date", "09.08.2019", "sanction_date", 1.0)


def _paper(day: str) -> tuple[str, list[Answer]]:
    return ("loan_agreement", [_name("ASHA TESTAMMA"), ("", "", day, "dob", 1.0)])


def test_the_sanction_day_of_the_loan_papers_beats_a_later_letter() -> None:
    row = _row(
        FORM,
        ("sanction_letter", [_name("ASHA TESTAMMA"), LETTER]),
        _paper("05.03.2012"),
        ("sanction_letter", [_name("ASHA TESTAMMA"), LATER]),
    )
    assert row["sanction_date"] == "05/03/2012"


def test_a_labelled_sanction_date_counts() -> None:
    told: Answer = ("", "Date of sanction", "07/03/2012", "sanction_date", 1.0)
    row = _row(
        ("application_form", [_name("ASHA TESTAMMA"), told]),
        ("sanction_letter", [_name("ASHA TESTAMMA"), LATER]),
    )
    assert row["sanction_date"] == "07/03/2012"


def test_two_labelled_sanction_dates_settle_nothing() -> None:
    old: Answer = ("", "Date of Sanction", "01/02/2009", None, 1.0)
    own: Answer = ("B", "i) Date of sanction", "05/03/2012", None, 1.0)
    row = _row(
        ("application_form", [_name("ASHA TESTAMMA"), old]),
        ("verification_report", [own]),
        ("sanction_letter", [_name("ASHA TESTAMMA"), LETTER]),
        _paper("05.03.2012"),
    )
    assert row["sanction_date"] == "05/03/2012"


@pytest.mark.parametrize(
    ("kind", "section", "label", "value", "column"),
    [
        (
            "bank_statement",
            "Account",
            "Operated by",
            "Either or Survivor",
            "address_city",
        ),
        ("form_continuation", "", "400123", "400123", "address_pincode"),
        ("application_form", "", "E-mail", "abcd@efgh9000012345xy", "email_id"),
    ],
)
def test_words_that_are_no_value_are_left_out(
    kind: str, section: str, label: str, value: str, column: str
) -> None:
    answer: Answer = (section, label, value, column, 1.0)
    assert _row(FORM, (kind, [_name("ASHA TESTAMMA"), answer]))[column] is None


def test_a_short_birth_year_after_the_loan_is_another_date() -> None:
    signed: Answer = ("", "Date", "05/03/2008", None, 1.0)
    late: Answer = ("", "Date of birth", "30/9/11", "dob", 1.0)
    early: Answer = ("", "Date of birth", "30/9/71", "dob", 1.0)
    page = [_name("ASHA TESTAMMA"), signed]
    assert _row(("application_form", [*page, late]))["dob"] is None
    assert _row(("application_form", [*page, early]))["dob"] == "30/09/71"


def test_the_account_under_its_heading_beats_the_mobile() -> None:
    mobile: Answer = ("", "Mobile", "9000055001", "mobile_no", 1.0)
    bare: Answer = ("", "", "9000055001", "savings_account_no", 1.0)
    own: Answer = (
        "Current/SB account No",
        "",
        "700012345",
        "savings_account_no",
        1.0,
    )
    row = _row(
        ("application_form", [_name("ASHA TESTAMMA"), mobile, bare]),
        ("promissory_note", [_name("ASHA TESTAMMA"), own]),
    )
    assert row["savings_account_no"] == "700012345"


def test_an_address_read_whole_is_split() -> None:
    whole: Answer = (
        "Address",
        "Address",
        "Address: S/O:Kalidas, 12/34, NORTH TEST STREET, Oldtown, Madurai, Tamil Nadu",
        "address_line1",
        1.0,
    )
    row = _row(FORM, ("id_card", [_name("ASHA TESTAMMA"), whole]))
    assert row["address_line1"] == "12/34"
    assert row["address_line2"] == "NORTH TEST STREET"
    assert row["address_state"] == "Tamil Nadu"


def test_the_year_it_began_is_not_the_work() -> None:
    work: Answer = (
        "",
        "Nature of business and when established",
        "Toys, candles = 2002",
        "business_type",
        1.0,
    )
    row = _row(("application_form", [_name("ASHA TESTAMMA"), work]))
    assert row["business_type"] == "Toys, candles"


def test_an_exclamation_mark_in_a_rate_is_a_one() -> None:
    rate: Answer = ("", "Rate of interest", "!1:0", "roi", 1.0)
    row = _row(FORM, ("promissory_note", [_name("ASHA TESTAMMA"), rate]))
    assert row["roi"] == "11.0"


def test_a_state_that_two_other_boxes_show_is_used() -> None:
    def box(section: str, state: str, sure: float) -> list[Answer]:
        return [
            (section, "Address 1", "12", "address_line1", 1.0),
            (section, "State", state, "address_state", sure),
        ]

    def row(other: str) -> dict[str, str | None]:
        return _row(
            (
                "application_form",
                [
                    _name("ASHA TESTAMMA"),
                    *box("Current Residence", "KERALA", 0.08),
                    *box("Parent's Residence", "KERALA", 1.0),
                    *box("Office", other, 1.0),
                ],
            )
        )

    assert (row("KERALA")["address_state"] or "").upper() == "KERALA"
    assert row("GOA")["address_state"] is None


@pytest.mark.parametrize(
    ("read", "written"), [("ஆண்", "Male"), ("பெண்", "Female"), ("ஆண்/பெண்", None)]
)
def test_a_gender_in_an_indian_language(read: str, written: str | None) -> None:
    told: Answer = ("2", "பால்", read, "gender", 1.0)
    row = _row(("application_form", [_name("ASHA TESTAMMA"), told]))
    assert row["gender"] == written
    option: Answer = ("2", "Female", read, "gender", 1.0)
    row = _row(("application_form", [_name("ASHA TESTAMMA"), option]))
    assert row["gender"] is None


def test_a_birth_date_beside_another_name_is_not_the_customers() -> None:
    other: Answer = ("", "Proposer", "RAVI SAMPLEGOWDA", "customer_name", 1.0)
    early: Answer = ("", "Date of Birth", "11/02/1961", "dob", 1.0)
    own: Answer = ("", "Date of Birth", "21/07/1985", "dob", 1.0)
    row = _row(
        FORM,
        ("loan_agreement", [other, early]),
        ("application_form", [_name("ASHA TESTAMMA"), own]),
    )
    assert row["dob"] == "21/07/1985"


def test_a_rate_on_two_pages_names_the_first() -> None:
    rate: Answer = ("", "Rate of interest", "12.5%", "roi", 1.0)
    page = ("promissory_note", [_name("ASHA TESTAMMA"), rate])
    assert (_row(FORM, page, page)["page_no_of_roi"] or "").startswith("2")
