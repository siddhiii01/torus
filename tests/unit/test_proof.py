"""One part of a file proves or corrects another. Invented data."""

from __future__ import annotations

from tests.unit.test_misfits import Answer, _rows

LOAN = "700000001"


def _row(*pages: tuple[str, list[Answer]], stem: str = LOAN) -> dict[str, str | None]:
    return {key: cell.value for key, cell in _rows(*pages, stem=stem)[0].items()}


def _name(value: str, sure: float = 0.99) -> Answer:
    return ("Applicant", "Applicant Name", value, "customer_name", sure)


def test_the_policy_for_this_loan_names_the_customer() -> None:
    def row(number: str) -> dict[str, str | None]:
        insured = "Name of Insured"
        text = f"A. TESTAMMA, A/C NO: {number}"
        return _row(
            ("sanction_letter", [_name("A. Testanwar")]),
            (
                "brochure_terms",
                [
                    ("SCHEDULE", insured, text, "customer_name", 1.0),
                    ("Insured", "", "Kerala-600001", "address_pincode", 1.0),
                ],
            ),
        )

    own = row(LOAN)
    assert own["customer_name"] == "A. TESTAMMA"
    assert (own["address_state"], own["address_pincode"]) == ("Kerala", "600001")
    assert row("700000999")["customer_name"] == "A. Testanwar"


def test_a_spelling_that_card_and_form_share_wins() -> None:
    card: Answer = ("", "Name", "RAVEENDRAN PILLAI", "person_name", 1.0)
    row = _row(
        ("application_form", [_name("RAVENDRAN PILLAI")]),
        ("application_form", [_name("RAVEENDRAN PILLAI")]),
        ("id_card", [card]),
    )
    assert row["customer_name"] == "RAVEENDRAN PILLAI"


def test_printed_words_after_a_name_are_not_part_of_it() -> None:
    row = _row(("application_form", [_name("Asha Test son/wife/daughter of")]))
    assert row["customer_name"] == "Asha Test"


def test_a_rate_without_a_label_must_look_like_one() -> None:
    def rate(value: str) -> str | None:
        answers: list[Answer] = [_name("ASHA TEST"), ("", "", value, "roi", 1.0)]
        return _row(("sanction_letter", answers))["roi"]

    assert rate("12.25") == "12.25"
    assert rate("45000/") is None
    assert rate("0.25") is None


def test_home_and_office_number_one_digit_apart() -> None:
    def mobile(*more: tuple[str, list[Answer]]) -> str | None:
        home: Answer = ("Current Residence", "Mobile", "9000055001", "mobile_no", 1.0)
        office: Answer = ("Office", "Mobile", "9000051001", "mobile_no", 1.0)
        form = ("application_form", [_name("ASHA TEST"), home])
        return _row(form, ("application_form", [office]), *more, stem="x")["mobile_no"]

    assert mobile() == "9000055001"
    third: Answer = ("Call", "Mobile #", "9000051001", "mobile_no", 1.0)
    assert mobile(("verification_report", [third])) == "9000051001"


def test_a_street_misread_once_is_spelt_as_on_three_pages() -> None:
    def page(kind: str, street: str) -> tuple[str, list[Answer]]:
        home: Answer = ("Current Residence", "Address 2", street, "address_line2", 0.99)
        return (kind, [_name("ASHA TEST"), home])

    row = _row(
        page("application_form", "LOTUSVIYAP STREET"),
        page("other", "LOTUSVIYAR STREET"),
        page("other", "Lotusviyar Street"),
        page("other", "LOTUSVIYAR STREET"),
    )
    assert "lotusviyar" in (row["address_line2"] or "").casefold()


def test_the_towns_bank_and_the_fathers_papers_are_not_the_customers() -> None:
    row = _row(
        (
            "application_form",
            [
                _name("ASHA TEST"),
                ("Coastal Bank", "Sample Town", "600001", "address_pincode", 1.0),
                ("Father's income", "PAN", "ABCPE1234F", "pan", 1.0),
            ],
        )
    )
    assert row["address_pincode"] is None
    assert row["pan"] is None


def test_a_bank_branch_is_no_city_and_a_city_zone_is_no_line() -> None:
    home = "1. Full name and address"
    row = _row(
        (
            "application_form",
            [
                _name("ASHA TEST"),
                ("Bank Details", "Branch", "PARKSIDE KOLKATA", "address_city", 0.98),
                (home, "", "15/7, Lake St", "address_line1", 0.9),
                (home, "", "Kol-9", "address_line3", 0.96),
                (home, "", "Kolkata", None, 0.96),
            ],
        )
    )
    assert row["address_city"] == "Kolkata"
    assert row["address_line3"] is None


def test_fees_account_types_and_samples_answer_nothing() -> None:
    row = _row(
        (
            "application_form",
            [
                _name("ASHA TEST"),
                ("Charges", "EMI Amount", "54", "roi", 1.0),
                ("Bank", "Nature of Account", "Savings", "nature_of_facility_docs", 1),
                ("Card", "", "4000 12345678 0000", "savings_account_no", 1.0),
                ("Work", "Type", "Proprietorship/Partnership", "constitution", 1.0),
            ],
        ),
        (
            "bank_statement",
            [
                ("", "54321-50", "54321-50", "landline_no", 1.0),
                ("Phone Company Limited", "Tel.", "9000000009", "mobile_no", 1.0),
            ],
        ),
    )
    for key in ("roi", "nature_of_facility_docs", "savings_account_no"):
        assert row[key] is None
    for key in ("landline_no", "mobile_no"):
        assert row[key] is None
    assert row["constitution"] == "Individual"  # the usual value, not the sample


def test_papers_of_another_applicant_are_not_used() -> None:
    def mobile(name: str) -> str | None:
        report: list[Answer] = [
            ("Call", "Applicant Name", name, "customer_name", 1.0),
            ("Call", "Mobile #", "9000000001", "mobile_no", 1.0),
        ]
        form = ("application_form", [_name("ASHA MENON")])
        return _row(form, form, ("verification_report", report))["mobile_no"]

    assert mobile("ASHA MENON") == "9000000001"
    assert mobile("VIKRAM SOLANKI") is None


def test_the_full_typed_name_beats_initials() -> None:
    card: Answer = ("", "Name", "Nalini Asha Menon", "person_name", 1.0)
    row = _row(
        ("application_form", [_name("N. A. MENON")]),
        ("approval_memo", [_name("NALINI ASHA MENON")]),
        ("id_card", [card]),
    )
    assert row["customer_name"] == "NALINI ASHA MENON"


def test_a_house_number_read_unsurely_follows_two_sure_pages() -> None:
    def page(kind: str, text: str, key: str, sure: float) -> tuple[str, list[Answer]]:
        home: Answer = ("Current Residence", "Address", text, key, sure)
        return (kind, [_name("ASHA TEST"), home])

    row = _row(
        page("application_form", "152 LAKESIDE ROAD", "address_line2", 0.6),
        page("verification_report", "132 Lakeside Road", "address_line1", 1.0),
        page("photo_signature", "132 Lakesid Road", "address_line1", 1.0),
    )
    assert "152" not in f"{row['address_line1']} {row['address_line2']}"


def test_a_ration_card_shown_to_the_visitor_is_found() -> None:
    proof: Answer = ("Add proof", "-", "12/W/0123456 (R/C)", "address_line1", 0.6)
    mobile: Answer = ("Call", "Mobile #", "9000000001", "mobile_no", 1.0)
    row = _row(
        ("application_form", [_name("ASHA TEST")]),
        ("verification_report", [_name("ASHA TEST"), mobile, proof]),
    )
    assert row["ration_card"] == "12/W/0123456"
