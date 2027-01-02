"""Values of a guarantor, a relative or a shop are not the customer's. Invented data."""

from __future__ import annotations

from tests.unit.test_misfits import Answer, _rows

LOAN: Answer = ("Borrower", "Name", "ASHA MENON", "customer_name", 0.99)


def _loan(*pages: tuple[str, list[Answer]]) -> dict[str, str | None]:
    both = [("application_form", [LOAN]), ("loan_agreement", [LOAN])]
    return {key: cell.value for key, cell in _rows(*both, *pages)[0].items()}


def test_a_card_in_another_name_is_not_the_customers() -> None:
    def card(name: str) -> dict[str, str | None]:
        return _loan(
            (
                "id_card",
                [
                    ("", "Name", name, "person_name", 1.0),
                    ("", "Date of Birth", "01/02/1970", "dob", 1.0),
                ],
            )
        )

    assert card("ASHA MENON")["dob"] == "01/02/1970"
    assert card("RAVI KUMAR")["dob"] is None


def test_a_family_card_gives_the_customers_own_date_of_birth() -> None:
    row = _loan(
        (
            "id_card",
            [
                ("Household card", "Head", "Ravi Kumar", "person_name", 1.0),
                ("", "Date of Birth", "01/02/1970", "dob", 1.0),
                ("Family Members Details", "Name", "Asha", "person_name", 1.0),
                ("Family Members Details", "Date of Birth", "03/04/1975", "dob", 1.0),
            ],
        )
    )
    assert row["dob"] == "03/04/1975"


def test_numbers_of_neighbours_asked_and_of_shops_are_left_out() -> None:
    asked = "Name and address of the persons/firms from whom information is gathered"
    row = _loan(
        ("verification_report", [(asked, "Ph", "9000000001", "mobile_no", 1.0)]),
        ("invoice", [("", "Cell", "9000000002", "mobile_no", 1.0)]),
    )
    assert row["mobile_no"] is None


def test_a_name_after_wife_of_is_the_husbands() -> None:
    row = _loan(
        (
            "promissory_note",
            [
                ("", "Name", "W/o R. Kumaran", "person_name", 1.0),
                ("", "Signature", "R. Kumaran", "person_name", 1.0),
            ],
        ),
        ("loan_agreement", [("", "Name", "ASHA MENON", "person_name", 0.9)]),
    )
    assert row["person_name"] == "ASHA MENON"


def test_the_rate_on_the_sanction_paper_comes_first() -> None:
    row = _loan(
        ("application_form", [("", "Rate of Interest", "12.5%", "roi", 0.97)]),
        ("sanction_letter", [("", "Rate of Interest", "11.5% Monthly", "roi", 0.97)]),
    )
    assert row["roi"] == "11.5%"


def test_printed_choices_and_money_are_no_answers() -> None:
    row = _loan(
        (
            "application_form",
            [
                ("", "Nature of dealing", "Good/Bad/New", "business_type", 1.0),
                ("", "Nature of business", "Tailoring", "business_type", 0.85),
                ("Home", "Address", "Rs. 22,500/-", "address_line2", 1.0),
            ],
        )
    )
    assert row["business_type"] == "Tailoring"
    assert row["address_line2"] is None


def test_a_name_in_one_word_or_two_is_the_same_person() -> None:
    typed: Answer = ("", "Name", "ASHA LATHA M", "customer_name", 0.99)
    rows = _rows(
        ("application_form", [typed]),
        ("loan_agreement", [typed]),
        (
            "id_card",
            [
                ("", "Name", "Ashalatha", "person_name", 1.0),
                ("", "Date of Birth", "01/02/1970", "dob", 1.0),
            ],
        ),
    )
    assert rows[0]["dob"].value == "01/02/1970"


def test_short_labels_for_a_savings_account_and_a_mobile_number() -> None:
    row = _loan(
        (
            "application_form",
            [
                ("", "SB", "1234567890", "savings_account_no", 1.0),
                ("", "Mob:", "90000 00001.", "mobile_no", 1.0),
            ],
        ),
    )
    assert row["savings_account_no"] == "1234567890"
    assert row["mobile_no"] == "9000000001"


def test_the_door_number_other_pages_agree_on_is_written_for_a_check() -> None:
    def address(door: str) -> list[Answer]:
        return [
            ("Current Residence", "Address 1", door, "address_line1", 0.98),
            (
                "Current Residence",
                "Address 2",
                "MANGO GARDEN STREET",
                "address_line2",
                0.98,
            ),
            ("Current Residence", "City", "Chennai", "address_city", 0.98),
        ]

    copies = [("Permanent", "Address", "12, MANGO GARDEN STREET", None, 0.98)]
    rows = _rows(
        ("application_form", address("112")),
        ("verification_report", copies),
        ("bank_statement", copies),
    )
    cell = rows[0]["address_line1"]
    assert cell.value == "12"
    assert "READ AS: 112" in (cell.reason or "")


def test_a_house_number_on_a_card_may_be_its_own_label() -> None:
    row = _loan(
        (
            "id_card",
            [
                ("", "Name", "ASHA MENON", "person_name", 1.0),
                ("Address", "12/34", "12/34", "address_line1", 1.0),
            ],
        )
    )
    assert row["address_line1"] == "12/34"


def test_the_end_of_the_loan_number_misread_is_no_mobile_number() -> None:
    page = [("", "", "9012300045", "mobile_no", 1.0)]
    rows = _rows(("application_form", page), stem="770901230045")
    assert rows[0]["mobile_no"].value is None


def test_the_insurers_details_are_not_the_customers() -> None:
    row = _loan(
        (
            "invoice",
            [
                ("Issuing Office", "Code", "12/3 Mango Street", "address_line1", 1.0),
                ("", "Service Tax PAN", "AAACT1234C", "pan", 1.0),
            ],
        ),
        ("sanction_letter", [("Premium Details", "Rate %", "2.50", "roi", 1.0)]),
        ("promissory_note", [("", "account as on", "30/09/2011", "dob", 1.0)]),
        ("application_form", [("", "Mobile", "04412-220075", "mobile_no", 1.0)]),
    )
    for key in ("address_line1", "pan", "roi", "dob", "mobile_no"):
        assert row[key] in (None, "Not found"), key


def test_state_and_pin_code_written_together() -> None:
    home: list[Answer] = [
        ("Address", "House No", "12-34", "address_line1", 1.0),
        ("Address", "", "Andhra Pradesh - 500001", "address_state", 1.0),
    ]
    assert _loan(("application_form", home))["address_state"] == "Andhra Pradesh"


def test_a_sanction_ticket_without_its_title_and_its_date() -> None:
    ticket: list[Answer] = [
        ("Sub", "", "Sanction of credit facility", None, 1.0),
        ("Date", "", "17:11:2008", "sanction_date", 1.0),
    ]
    signed: list[Answer] = [("", "Date", "17/11/2008", None, 1.0)]
    row = _loan(
        ("sanction_letter", ticket),
        ("promissory_note", signed),
        ("application_form", signed),
    )
    assert row["sanction_ticket"] == "ST"
    assert row["sanction_date"] == "17/11/2008"


def test_the_house_number_on_most_pages_is_the_customers() -> None:
    def door(number: str) -> list[Answer]:
        return [("", "HNo", number, "address_line1", 0.97)]

    row = _loan(
        ("loan_agreement", door("47/999")),
        ("application_form", door("12-34")),
        ("application_form", door("1234")),
        ("promissory_note", door("12-34")),
    )
    assert row["address_line1"] in ("12-34", "1234")


def test_a_list_of_people_gives_no_address() -> None:
    places = ("Mango Garden", "Temple Road West", "Old Fort Colony")
    people: list[Answer] = [
        ("Annexure", "Address", place, "address_line3", 1.0) for place in places
    ]
    assert _loan(("form_continuation", people))["address_line3"] is None
