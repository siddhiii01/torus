"""Only what is read, surely and in its own section, is written (synthetic values)."""

from __future__ import annotations

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1")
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
