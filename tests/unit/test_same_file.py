"""Small slips that the rest of the same file settles (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.mapping.rows import PageOwner
from torus.readers.general_vlm.ask_fields import build_ask_messages
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1")
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
HOME, WORK = "Current Residence", "Office"
# section, label, value, column the model named, how sure it was
Text = tuple[str, str, str, str | None, float]
NAME: Text = ("Personal Details", "Name", "SYNTHA MODEL", "customer_name", 0.95)


def _rows(
    *pages: tuple[str, list[Text]],
    look: str | None = None,
    look_at: str = "PIN Code",
    file_stem: str = "scan",
) -> list[dict[str, FieldValue]]:
    saved = SavedReadings(
        file_stem=file_stem,
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
        asked=True,
        pages=[
            SavedPage(
                index=i,
                page_type=kind,
                texts=[
                    TranscribedText(
                        section=section,
                        label=label,
                        value=value,
                        piece=PIECE,
                        model_confidence=sure,
                        asked_field=key,
                        second_look=look if label == look_at else None,
                    )
                    for section, label, value, key, sure in texts
                ],
            )
            for i, (kind, texts) in enumerate(pages)
        ],
    )
    result = rebuild(saved, TEMPLATE, config_hash="x", by_rule=True)
    return [dict(row) for row in result.rows]


def _home(line1: float = 0.2, pin: str = "700019") -> list[Text]:
    return [
        NAME,
        (HOME, "Address 1", "73/2 SAMPEL LAME", "address_line1", line1),
        (HOME, "Address 2", "NORTH GARDFN", "address_line2", 0.6),
        (HOME, "PIN Code", pin, "address_pincode", 0.95),
    ]


def _bill(pin: str = "700019") -> list[Text]:
    label = "Your Name & Address"
    lines = ["SYNTHA MODEL", "NO-12/3", "SAMPLE LANE", "NORTH GARDEN"]
    return [(label, label, text, None, 0.99) for text in [*lines, pin]]


def test_a_typed_copy_of_the_home_address_replaces_unsure_handwriting() -> None:
    row = _rows(("application_form", _home()), ("bank_statement", _bill()))[0]
    lines = [row[f"address_line{n}"].value for n in (1, 2, 3)]
    assert lines == ["NO-12/3", "SAMPLE LANE", "NORTH GARDEN"]
    assert row["address_line1"].evidence[0].page_index == 1
    assert "73/2 SAMPEL LAME" in (row["address_line1"].reason or "")
    assert row["address_line1"].status.value == "needs_review"


@pytest.mark.parametrize(
    ("form", "bill"),
    [(_home(line1=0.95), _bill()), (_home(), _bill(pin="600099"))],
    ids=["the form was read surely", "another address"],
)
def test_other_addresses_and_sure_ones_stay(form: list[Text], bill: list[Text]) -> None:
    row = _rows(("application_form", form), ("bank_statement", bill))[0]
    assert "12/3" not in (row["address_line1"].value or "")


def test_a_misspelled_state_takes_the_one_read_elsewhere() -> None:
    home: Text = (HOME, "State", "KERALE", "address_state", 0.9)
    work: Text = (WORK, "State", "KERALA", "address_state", 0.9)
    assert (
        _rows(("application_form", [*_home(), home, work]))[0]["address_state"].value
        == "KERALA"
    )
    alone = _rows(("application_form", [*_home(), home]))[0]["address_state"]
    assert alone.value == "KERALE"  # nothing else was read: it is not invented


@pytest.mark.parametrize(("look", "written"), [("unclear", "700019"), (None, "700018")])
def test_only_an_unconfirmed_pin_takes_the_one_read_twice(
    look: str | None, written: str
) -> None:
    seen: list[Text] = [("Bill", "Pin", "700019", None, 0.99)]
    row = _rows(
        ("application_form", _home(pin="700018")),
        ("bank_statement", seen),
        ("bank_statement", seen),
        look=look,
    )[0]
    assert row["address_pincode"].value == written


def test_an_area_code_in_its_own_box_belongs_to_the_number_beside_it() -> None:
    phone: Text = (HOME, "Tel. No.", "23456789", "landline_no", 0.95)
    code: Text = (HOME, "Tel. No.", "033", None, 0.95)
    row = _rows(("application_form", [*_home(), code, phone]))[0]
    assert (row["std_code"].value, row["landline_no"].value) == ("033", "23456789")


def test_the_role_printed_beside_the_customers_name_is_used() -> None:
    letter: Text = ("", "From (Borrower)", "SYNTHA MODEL", "customer_name", 0.9)
    row = _rows(("application_form", _home()), ("loan_agreement", [letter]))[0]
    assert row["customer_type"].value == "Borrower"
    assert "THE USUAL VALUE" not in (row["customer_type"].reason or "")
    other: Text = ("", "Guarantor of the borrower", "SYNTHA MODEL", "person_name", 0.9)
    row = _rows(("application_form", _home()), ("loan_agreement", [other]))[0]
    # Not read from this label: only the usual value of the main customer.
    assert "THE USUAL VALUE" in (row["customer_type"].reason or "")


def test_a_landmark_is_said_once_and_without_its_label() -> None:
    form = _home(line1=0.95)
    form.append((HOME, "Address 3", "LAKE ROAD", "address_line3", 0.95))
    form.append((HOME, "Landmark", "LAKE ROAD METRO", "address_line3", 0.95))
    row = _rows(("application_form", form))[0]
    assert (row["address_line3"].value or "").count("LAKE ROAD") == 1


def test_the_short_prompt_asks_for_margin_notes_and_area_codes() -> None:
    system = build_ask_messages([], short=True)[0]["content"]
    assert "margin" in system and "area code" in system
    assert "margin" not in build_ask_messages([])[0]["content"]


@pytest.mark.parametrize(
    ("city", "number", "code"),
    [
        ("NEW DELHI", "23456789", "011"),
        ("N. DELHI", "23456789", "011"),
        ("JAIPUR", "2345678", "0141"),
        ("JAIPUR", "23456789", None),  # one digit too many for this city
        ("SAMPLEPUR", "23456789", None),
    ],
)
def test_a_code_that_was_not_read_is_the_one_of_the_city(
    city: str, number: str, code: str | None
) -> None:
    form = [
        *_home(),
        (HOME, "City", city, "address_city", 0.95),
        (HOME, "Tel. No.", number, "landline_no", 0.95),
    ]
    cell = _rows(("application_form", form))[0]["std_code"]
    assert cell.value == code
    assert code is None or cell.status.value == "needs_review"


def test_a_code_that_was_read_is_kept_and_none_is_written_without_a_number() -> None:
    city: Text = (HOME, "City", "KOLKATA", "address_city", 0.95)
    phone: Text = (HOME, "Tel. No.", "044-23456789", "landline_no", 0.95)
    form = [*_home(), city]
    assert _rows(("application_form", [*form, phone]))[0]["std_code"].value == "044"
    assert _rows(("application_form", form))[0]["std_code"].value is None


def test_the_printed_label_of_a_home_report_gives_the_lines_and_the_phone() -> None:
    form: list[Text] = [
        NAME,
        (HOME, "Address 1", "#17 NORTN GARDFN", "address_line1", 0.5),
        (HOME, "Address 2", "SANPLE MAIN ROAO", "address_line2", 0.6),
        (HOME, "PIN Code", "700019", "address_pincode", 0.95),
        (HOME, "Tel. No.", "23456780", "landline_no", 0.5),
    ]
    label = (
        "ADDRESS:12 NORTH GARDEN SAMPLE MAIN ROAD CITY:KOLKATA "
        "PIN-CODE:700019 PHONE:23456789"
    )

    def report(section: str) -> list[Text]:
        return [(section, "", label, "address_line1", 0.7)]

    home = report("Residence address with pin code")
    row = _rows(("application_form", form), ("verification_report", home))[0]
    lines = [row[f"address_line{n}"].value for n in (1, 2, 3)]
    assert lines == ["12", "NORTH GARDEN", "SAMPLE MAIN ROAD"]
    assert row["landline_no"].value == "23456789"
    work = report("Office address with PIN")
    row = _rows(("application_form", form), ("verification_report", work))[0]
    assert row["address_line1"].value != "12"


@pytest.mark.parametrize(
    ("text", "key"),
    [
        (("Contact us", "Call at", "9812345670", "mobile_no", 1.0), "mobile_no"),
        (("", "Rate of Interest", "1-2 years 4% 3 years 2%", "roi", 0.9), "roi"),
        (("", "Occupation", "KOLKATA", "business_type", 0.9), "business_type"),
        (("", "Occupation", "12 NORTH ROAD", "business_type", 0.9), "business_type"),
    ],
)
def test_values_that_cannot_be_an_answer_are_not_written(text: Text, key: str) -> None:
    form = [
        *_home(),
        (HOME, "Address 1", "12 NORTH ROAD", "address_line1", 0.95),
        (HOME, "City", "KOLKATA", "address_city", 0.95),
        text,
    ]
    assert _rows(("application_form", form))[0][key].value in (None, "Not found")


def test_an_address_on_a_card_that_nobody_could_confirm_makes_no_row() -> None:
    def card(look: str | None) -> int:
        line: Text = ("Permanent address", "PIN Code", "600099", "address_pincode", 0.6)
        return len(_rows(("application_form", _home()), ("id_card", [line]), look=look))

    assert card("unclear") == 1


def test_a_full_stop_behind_a_phone_number_is_left_out() -> None:
    phone: Text = (HOME, "Tel. No.", "23456789.", "landline_no", 0.95)
    city: Text = (HOME, "City", "KOLKATA", "address_city", 0.95)
    row = _rows(("application_form", [*_home(), city, phone]))[0]
    assert (row["landline_no"].value, row["std_code"].value) == ("23456789", "033")


def test_the_loan_number_of_the_file_is_not_the_savings_account() -> None:
    form = [
        *_home(),
        ("", "Account No.", "12345678901", "savings_account_no", 1.0),
        ("", "SB No.", "55566677788", "savings_account_no", 0.9),
    ]
    page = ("application_form", form)
    loan = _rows(page, file_stem="12345678901")[0]
    assert loan["savings_account_no"].value == "55566677788"
    only = _rows(("application_form", form[:-1]), file_stem="12345678901")[0]
    assert not only["savings_account_no"].value
    assert not only["source_of_savings_acc_no"].value


def test_town_and_pin_code_are_no_address_line() -> None:
    form = [
        *_home(line1=0.95),
        (HOME, "City", "SAMPLETOWN", "address_city", 0.95),
        ("Address", "Address", "SAMPLETOWN - 700019", "address_line1", 1.0),
    ]
    rows = _rows(("application_form", form))
    lines = [row[f"address_line{n}"].value or "" for row in rows for n in (1, 2, 3)]
    assert not any("700019" in line or "SAMPLETOWN" in line for line in lines)


@pytest.mark.parametrize(("street", "homes"), [("12 NORTH ROAD", 1), ("9 EAST ST", 2)])
def test_the_employers_address_on_a_staff_card_is_no_home(
    street: str, homes: int
) -> None:
    form = [
        *_home(line1=0.95),
        (WORK, "Address 1", "12 NORTN ROAD", "address_line1", 0.9),
        (WORK, "PIN Code", "700020", "address_pincode", 0.95),
    ]
    card = [
        ("", "", street, "address_line1", 0.95),
        ("", "PIN", "700055", "address_pincode", 0.95),
    ]
    rows = _rows(("application_form", form), ("id_card", card))
    kinds = [row["address_type"].value or "" for row in rows]
    assert sum(kind.startswith("H") for kind in kinds) == homes
