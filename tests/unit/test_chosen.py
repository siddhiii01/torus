"""The sure reading, or that of most papers, is the one written. Invented data."""

from __future__ import annotations

from tests.unit.test_misfits import Answer
from tests.unit.test_one_home import _home
from tests.unit.test_proof import _name, _row

NAME = _name("ASHA TESTAMMA")
HOME = _home(("line1", "18", 1.0), ("line2", "Lotus Road", 1.0))


def _named(text: str, sure: float) -> Answer:
    return ("", "Name", text, "customer_name", sure)


def test_the_name_spelled_alike_on_more_papers() -> None:
    row = _row(
        ("application_form", [_named("Asha Testamna", 0.9), *HOME]),
        ("sanction_letter", [_named("Sri Asha Testamma", 1.0)]),
        ("approval_memo", [_named("Asha Testamma, D/o Ravi", 1.0)]),
    )
    assert row["customer_name"] == "Asha Testamma"


def test_a_name_on_one_other_paper_changes_nothing() -> None:
    row = _row(
        ("application_form", [_named("Asha Testamna", 1.0), *HOME]),
        ("sanction_letter", [_named("Asha Testamma", 1.0)]),
    )
    assert row["customer_name"] in ("Asha Testamna", "Asha Testamma")


def test_a_sum_in_rupees_is_no_address_and_no_pin_code() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *HOME,
                ("Assets", "Total value Rs.", "625000", "address_pincode", 1.0),
                ("Assets", "Amount", "150000", "address_line3", 1.0),
            ],
        )
    )
    assert row["address_pincode"] is None
    assert row["address_line3"] is None


def test_a_clear_rate_beats_one_that_was_hardly_readable() -> None:
    row = _row(
        ("application_form", [NAME, *HOME]),
        ("receipt", [("", "roi", "8.5", "roi", 0.4)]),
        ("promissory_note", [NAME, ("", "", "11.25", "roi", 1.0)]),
    )
    assert row["roi"] == "11.25"


def test_the_birth_date_keeps_the_year_read_in_full() -> None:
    row = _row(
        (
            "application_form",
            [NAME, *HOME, ("", "Date of birth", "05/03/81", "dob", 1.0)],
        ),
        ("id_card", [NAME, ("", "Date of birth", "05.03.1981", "dob", 1.0)]),
    )
    assert row["dob"] == "05/03/1981"


def test_the_dialling_code_is_split_from_the_number() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *HOME,
                ("Home", "City", "Bangalore", "address_city", 1.0),
                ("Home", "Tel. No.", "08022334455", "landline_no", 1.0),
            ],
        )
    )
    assert (row["std_code"], row["landline_no"]) == ("080", "22334455")


def test_the_day_of_most_papers_is_the_sanction_date() -> None:
    day: Answer = ("", "Date", "14/08/2010", "", 1.0)
    row = _row(
        ("application_form", [NAME, *HOME, day]),
        ("promissory_note", [NAME, day]),
        ("loan_agreement", [NAME, day]),
    )
    assert row["sanction_date"] == "14/08/2010"


def test_an_unsure_district_gives_way_to_the_one_two_papers_show() -> None:
    clear: Answer = ("Address", "", "Dist- Lakepuram", "", 1.0)
    row = _row(
        (
            "promissory_note",
            [
                NAME,
                *_home(
                    ("line1", "Vill- Hilltop", 1.0), ("line2", "Dist-Lakopuran", 0.5)
                ),
            ],
        ),
        ("sanction_letter", [clear]),
        ("loan_agreement", [clear]),
    )
    assert row["address_line2"] is None
    assert row["address_line3"] == "Dist- Lakepuram"
    assert row["address_city"] == "Lakepuram"
