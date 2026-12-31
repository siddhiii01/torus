"""Only what is read, surely and in its own section, is written (synthetic values)."""

from __future__ import annotations

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1").model_copy(update={"only_written": True})
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
HOME = "Current Residence"
# section, label, value, column the model named, how sure it was
Text = tuple[str, str, str, str, float]
NAME: Text = ("Personal Details", "Name", "SYNTHA MODEL", "customer_name", 0.95)
DOB: Text = ("Personal Details", "Date of Birth", "01/01/1974", "dob", 0.95)
DOOR: Text = (HOME, "Address 1", "12", "address_line1", 0.95)
STREET: Text = (HOME, "Address 2", "SAMPLE LANE", "address_line2", 0.95)


def _rows(*pages: tuple[str, list[Text]]) -> list[dict[str, FieldValue]]:
    saved = SavedReadings(
        file_stem="scan",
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
                    )
                    for section, label, value, key, sure in texts
                ],
            )
            for i, (kind, texts) in enumerate(pages)
        ],
    )
    result = rebuild(saved, TEMPLATE, config_hash="x", by_rule=True)
    return [dict(row) for row in result.rows]


def test_nothing_is_worked_out_from_another_value() -> None:
    pin: Text = (HOME, "PIN Code", "700019", "address_pincode", 0.95)
    phone: Text = (HOME, "Tel. No.", "23456789", "landline_no", 0.95)
    row = _rows(("application_form", [NAME, DOB, DOOR, STREET, pin, phone]))[0]
    assert row["address_pincode"].value == "700019"
    for key in ("address_state", "address_city", "std_code", "constitution"):
        assert row[key].value is None, key
    assert row["customer_type"].value is None


def test_a_zone_number_is_not_a_pin_code() -> None:
    line: Text = (
        HOME,
        "Address 1",
        "5 Hill Street, Kolkata - 29",
        "address_line1",
        0.9,
    )
    row = _rows(("application_form", [NAME, line]))[0]
    assert row["address_pincode"].value is None


def test_an_unsure_reading_leaves_the_cell_empty_and_stays_in_the_note() -> None:
    unsure: Text = (HOME, "Address 2", "SAMPEL LANE", "address_line2", 0.2)
    cell = _rows(("application_form", [NAME, DOOR, unsure]))[0]["address_line2"]
    assert cell.value is None
    assert "SAMPEL LANE" in (cell.reason or "")


def test_two_numbers_for_one_answer_leave_it_empty() -> None:
    first: Text = (HOME, "Mobile", "9812345670", "mobile_no", 0.95)
    second: Text = (HOME, "Mobile", "9767854321", "mobile_no", 0.95)
    form = [NAME, DOOR, STREET, first]
    cell = _rows(("application_form", [*form, second]))[0]["mobile_no"]
    assert cell.value is None
    assert "9812345670" in (cell.reason or "") and "9767854321" in (cell.reason or "")
    assert _rows(("application_form", form))[0]["mobile_no"].value == "9812345670"


def test_an_answer_of_another_section_is_not_used() -> None:
    office: Text = ("Office", "Mobile", "9812345670", "mobile_no", 0.95)
    row = _rows(("application_form", [NAME, DOOR, STREET, office]))[0]
    assert row["mobile_no"].value is None


def test_a_house_number_other_places_contradict_is_left_empty() -> None:
    misread: Text = (HOME, "Address 1", "16", "address_line1", 0.95)
    other = "Parent's Residence"
    form: list[Text] = [
        NAME,
        misread,
        STREET,
        (other, "Address 1", "10", "address_line1", 0.95),
        (other, "Address 2", "SAMPLE LANE", "address_line2", 0.95),
    ]
    bill: Text = ("", "", "10 SAMPLE LANE", "address_line1", 0.95)
    cell = _rows(("application_form", form), ("bank_statement", [bill]))[0][
        "address_line1"
    ]
    assert cell.value is None
    assert "16" in (cell.reason or "") and "10" in (cell.reason or "")


def test_a_row_without_a_first_line_keeps_its_type() -> None:
    office: list[Text] = [
        ("Office", "City", "KOLKATA", "address_city", 0.95),
        ("Office", "Address 1", "9 MARKET ROAD", "address_line1", 0.1),
    ]
    rows = _rows(("application_form", [NAME, DOOR, STREET, *office]))
    assert [row["address_type"].value for row in rows] == ["H", "W"]
    assert rows[1]["address_line1"].value is None


def test_permanent_and_employer_addresses_are_rows_of_their_own() -> None:
    present, permanent, work = (
        "Present Address",
        "Permanent Address",
        "Employer Details",
    )
    form: list[Text] = [
        NAME,
        (present, "Address", "12 SAMPLE LANE", "address_line1", 0.95),
        (present, "Landmark", "NEAR OLD CLOCK TOWER", "address_line3", 0.95),
        (present, "PIN Code", "700019", "address_pincode", 0.95),
        (present, "Mobile no.", "9812345670", "mobile_no", 0.95),
        (permanent, "Address", "54 HILL VIEW STREET", "address_line1", 0.95),
        (permanent, "Landmark", "NEAR SAMPLE MARKET", "address_line3", 0.95),
        (permanent, "PIN Code", "571401", "address_pincode", 0.95),
        (permanent, "Mobile no.", "9767854321", "mobile_no", 0.95),
        (work, "Employers Address", "9 MARKET ROAD", "address_line1", 0.95),
        (work, "PIN Code", "700001", "address_pincode", 0.95),
        ("Office", "City", "KOLKATA", "address_city", 0.95),
    ]
    rows = _rows(("application_form", form))
    assert [row["address_type"].value for row in rows] == ["H1", "H2", "W"]
    pins = [row["address_pincode"].value for row in rows]
    assert pins == ["700019", "571401", "700001"]
    assert "CLOCK TOWER" in (rows[0]["address_line3"].value or "")
    assert "SAMPLE MARKET" in (rows[1]["address_line3"].value or "")
    assert rows[2]["address_city"].value == "KOLKATA"  # one workplace, two headings
    assert rows[0]["mobile_no"].value == "9812345670"


def test_a_permanent_home_alone_is_the_main_address() -> None:
    form: list[Text] = [
        NAME,
        ("Permanent Address", "Address", "12 SAMPLE LANE", "address_line1", 0.95),
        ("Permanent Address", "PIN Code", "700019", "address_pincode", 0.95),
    ]
    (row,) = _rows(("application_form", form))
    assert row["address_type"].value == "H"
    assert row["address_pincode"].value == "700019"


def test_a_sanction_date_needs_a_label_that_says_so() -> None:
    sent: Text = ("Bank Use Only", "Sub. Date", "03/08/2016", "sanction_date", 0.95)
    row = _rows(("application_form", [NAME, sent]))[0]
    assert row["sanction_date"].value != "03/08/2016"
    real: Text = ("", "*Date of Sanction", "04/08/2016", "sanction_date", 0.95)
    row = _rows(("application_form", [NAME, sent, real]))[0]
    assert row["sanction_date"].value == "04/08/2016"


def test_the_back_of_a_bank_card_is_no_promissory_note() -> None:
    back: Text = ("", "NOT VALID UNLESS SIGNED", "7001", "", 0.95)
    form = ("application_form", [NAME])
    assert _rows(form, ("promissory_note", [back]))[0]["dpn"].value == "No"
    amount: Text = ("", "Rs", "25000", "", 0.95)
    assert _rows(form, ("promissory_note", [amount]))[0]["dpn"].value == "Yes"


def test_a_house_number_in_both_lines_is_written_once() -> None:
    twice = "39 SAMPLE LANE"
    form: list[Text] = [
        NAME,
        (HOME, "Building Name", "39", "address_line1", 0.95),
        (HOME, "Street Name", twice, "address_line2", 0.95),
    ]
    row = _rows(("application_form", form))[0]
    assert row["address_line1"].value == "39"
    assert row["address_line2"].value == "SAMPLE LANE"
    ordinal: Text = (HOME, "Street Name", "39TH CROSS", "address_line2", 0.95)
    row = _rows(("application_form", [*form[:2], ordinal]))[0]
    assert row["address_line2"].value == "39TH CROSS"
