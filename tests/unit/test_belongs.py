"""Values that belong to the bank, another person or another column. Invented data."""

from __future__ import annotations

import pytest

from tests.unit.test_misfits import Answer
from tests.unit.test_proof import LOAN, _name, _row

FORM = ("application_form", [_name("ASHA TESTAMMA")])


@pytest.mark.parametrize(
    ("kind", "section", "label", "value", "column"),
    [
        ("application_form", "KYC", "Voter ID No", "1234567890", "voter_id"),
        ("application_form", "KYC", "Ration Card No", "1234567890", "ration_card"),
        ("id_card", "Family Card", "", "2005 - 2009", "ration_card"),
        ("application_form", "Contact", "Mobile", "0000000000", "mobile_no"),
        ("application_form", "Contact", "Mobile", "(08000) 272510", "mobile_no"),
        ("promissory_note", "", "L.No.", "20/B3/2000", "dl_no"),
        ("application_form", "Branch code", "", "0917", "std_code"),
        ("loan_agreement", "13", "% against the securities", "25", "roi"),
        ("promissory_note", "", "Agreement dated", "23/01/1993", "dob"),
        ("invoice", "Item", "", "Machine", "business_type"),
        ("loan_agreement", "", "E-mail", "branch@testbank.co.in", "email_id"),
        (
            "application_form",
            "Documents submitted",
            "Proof",
            "Loan Agreement",
            "nature_of_facility_docs",
        ),
    ],
)
def test_a_value_of_something_else_is_left_out(
    kind: str, section: str, label: str, value: str, column: str
) -> None:
    answer: Answer = (section, label, value, column, 1.0)
    assert _row(FORM, (kind, [_name("ASHA TESTAMMA"), answer]))[column] is None


def test_the_phone_in_a_letterhead_is_the_banks() -> None:
    bank: Answer = ("Mobile No.", "", "9000055001", "mobile_no", 1.0)
    own: Answer = ("To", "Mobile", "9000066002", "mobile_no", 1.0)
    to: Answer = ("To", "", "ASHA TESTAMMA", "person_name", 1.0)
    assert _row(FORM, ("sanction_letter", [bank, to, own]))["mobile_no"] == "9000066002"


def test_the_card_of_the_guarantor_is_not_the_customers() -> None:
    guarantor: Answer = ("Guarantor", "Name", "B. KALIDAS", "person_name", 1.0)
    number: Answer = ("", "Aadhaar No", "2345 6789 0124", "aadhaar_no", 1.0)
    card: Answer = ("", "Name", "B Kalidas", "person_name", 1.0)
    form = ("application_form", [_name("ASHA TESTAMMA"), guarantor])
    assert _row(form, FORM, ("id_card", [card, number]))["aadhaar_no"] is None


def test_one_wrong_tick_does_not_beat_three_pages() -> None:
    def page(value: str) -> tuple[str, list[Answer]]:
        sex: Answer = ("Sex", "", value, "gender", 0.97)
        return ("application_form", [_name("ASHA TESTAMMA"), sex])

    row = _row(page("Male"), page("Female"), page("Female"), page("Female"))
    assert row["gender"] == "Female"


def test_a_ration_card_number_without_a_label() -> None:
    head: Answer = (
        "Family Card",
        "Head of family",
        "ASHA TESTAMMA",
        "person_name",
        1.0,
    )
    row = _row(FORM, ("id_card", [head, ("", "", "02/Y/000319", "", 1.0)]))
    assert row["ration_card"] == "02/Y/000319"


def test_the_email_with_the_customers_name_wins() -> None:
    def mail(value: str, sure: float) -> tuple[str, list[Answer]]:
        answer: Answer = ("Contact", "e-mail ID", value, "email_id", sure)
        return ("application_form", [_name("ASHA TESTAMMA"), answer])

    row = _row(mail("ashatestanma1@test.in", 0.98), mail("ashatestamma1@test.in", 0.6))
    assert row["email_id"] == "ashatestamma1@test.in"


def test_a_certificate_states_sex_and_birth() -> None:
    sex: Answer = ("Sex", "", "Male.", "", 1.0)
    born: Answer = ("Date of Birth as entered", "", "24.12.81. (in words)", "", 1.0)
    row = _row(FORM, FORM, ("other", [_name("ASHA TESTAMMA"), sex, born]))
    assert row["gender"] == "Male"
    assert row["dob"] == "24/12/81"


def test_a_sanction_paper_without_its_title() -> None:
    terms: list[Answer] = [
        (name, "", "x", "", 1.0) for name in ("Margin", "Interest", "Repayment")
    ]
    assert _row(FORM, ("sanction_letter", terms))["sanction_ticket"] == "ST"
    letter: Answer = ("Subject", "", "Your account", "", 1.0)
    assert _row(FORM, ("sanction_letter", [letter]))["sanction_ticket"] != "ST"


def test_four_digits_are_an_account_only_in_its_box() -> None:
    def account(*answers: Answer, kind: str = "application_form") -> str | None:
        return _row(FORM, (kind, [_name("ASHA TESTAMMA"), *answers]))[
            "savings_account_no"
        ]

    def answer(section: str, label: str, value: str, sure: float = 1.0) -> Answer:
        return (section, label, value, "savings_account_no", sure)

    box = answer("Bank Details", "Account No.", "4321")
    assert account(box) == "4321"
    assert account(answer("Bank Details", "Account No.", "4321", 0.7)) is None
    assert account(answer("Loan", "Amount", "4321")) is None
    assert account(box, kind="invoice") is None
    longer = answer("Bank Details", "Savings Account No", "500600700800")
    assert account(box, longer) == "500600700800"


def _sheet(kind: str, *answers: Answer) -> tuple[str, list[Answer]]:
    return (kind, [_name("ASHA TESTAMMA"), *answers])


def test_the_birth_date_of_the_add_on_card_holder() -> None:
    other: Answer = ("Add-on Card", "Date of Birth", "07/04/1959", "dob", 1.0)
    own: Answer = ("Personal Details", "Date of Birth", "10/10/1980", "dob", 1.0)
    assert _row(_sheet("application_form", other, own))["dob"] == "10/10/1980"


def test_the_number_of_a_loan_is_no_savings_account() -> None:
    loan: Answer = ("", "LN:", "500600700811", "savings_account_no", 1.0)
    box: Answer = ("Bank", "SB Account No.", "400300200100", "savings_account_no", 0.9)
    row = _row(FORM, _sheet("sanction_letter", loan), _sheet("promissory_note", box))
    assert row["savings_account_no"] == "400300200100"


def test_an_account_whose_label_became_the_heading() -> None:
    box: Answer = ("Account No.", "", "400300200100", "savings_account_no", 0.78)
    row = _row(_sheet("application_form", box))
    assert row["savings_account_no"] == "400300200100"


def test_the_line_of_activity_on_two_appraisals() -> None:
    work: Answer = ("Proposed Line of Activity", "", "Making paper cups", "", 1.0)
    caste: Answer = ("Religion", "Religion", "Testian", "business_type", 1.0)
    memo = _sheet("approval_memo", work)
    assert _row(FORM, _sheet("other", caste), memo, memo)["business_type"] == (
        "Making paper cups"
    )
    assert _row(FORM, _sheet("other", caste))["business_type"] is None


def test_gender_and_town_are_written_alone() -> None:
    sex: Answer = ("Personal", "Gender", "Male / M", "gender", 1.0)
    assert _row(_sheet("application_form", sex))["gender"] == "Male"


def test_a_pin_from_a_list_of_assets_or_a_shop() -> None:
    land: Answer = ("Assets", "Landed properties", "100000", "address_pincode", 1.0)
    shop: Answer = ("", "TESTPUR - 518601", "518601", "address_pincode", 1.0)
    row = _row(_sheet("application_form", land), _sheet("invoice", shop))
    assert row["address_pincode"] is None


def test_a_family_card_number_with_the_number_of_the_member() -> None:
    short: Answer = ("", "Ration Card No", "12/G/012345", "ration_card", 1.0)
    card: Answer = ("", "", "12/G/0123456/05", "", 1.0)
    row = _row(FORM, _sheet("approval_memo", short), _sheet("other", card))
    assert row["ration_card"] == "12/G/0123456"


def test_the_sanction_paper_with_the_number_of_the_file() -> None:
    def paper(day: str, rate: str, *more: Answer) -> tuple[str, list[Answer]]:
        dated: Answer = ("Date:", "", day, "sanction_date", 1.0)
        interest: Answer = ("", "Rate of Interest", rate, "roi", 1.0)
        return _sheet("sanction_letter", *more, dated, interest)

    number: Answer = ("", "", LOAN, "", 1.0)
    row = _row(FORM, paper("15.05.2008", "10.5%"), paper("20 OCT 2008", "7%", number))
    assert (row["sanction_date"], row["roi"]) == ("20/10/2008", "7%")
