"""Home and office as two rows, each checked as one address (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, ExtractionResult, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild
from torus.validate.format import plain_landline
from torus.validate.lookup import is_pin_area, state_of_pin

# These rules complete and correct an address: they rest while ``only_written`` is on.
TEMPLATE = (
    load_config()
    .template("deb_v1")
    .model_copy(
        update={
            "only_written": False,
            "min_model_confidence": 0.0,
            "client_rules": None,  # tested in test_client_rules.py
        }
    )
)
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
Texts = list[tuple[str, str, str]]
HOME: Texts = [
    ("Contact Details", "Address 1", "12 LAKE ROAD"),
    ("Contact Details", "Address 2", "GREEN PARK"),
    ("Contact Details", "City", "KOLKATA"),
    ("Contact Details", "PIN Code", "700019"),
]


def _build(
    *pages: tuple[str, Texts], sure: float = 0.99, template: TemplateConfig = TEMPLATE
) -> ExtractionResult:
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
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
                    )
                    for section, label, value in texts
                ],
            )
            for i, (kind, texts) in enumerate(pages)
        ],
    )
    return rebuild(saved, template, config_hash="x", by_rule=True)


def _column(result: ExtractionResult, key: str) -> list[str | None]:
    return [row[key].value for row in result.rows]


def test_an_office_block_without_a_heading_gets_its_own_row() -> None:
    form = [
        *HOME,
        ("", "Address 1", "77 MILL STREET"),
        ("", "City", "KOLKATA"),
        ("Contact Details", "PIN Code", "700001"),
        ("Contact Details", "Tel. No.", "033 23456789"),
    ]
    report: Texts = [
        ("", "Office address with PIN #", "77, Mill Street, 2nd floor"),
    ]
    result = _build(("application_form", form), ("verification_report", report))
    assert _column(result, "address_type") == ["H", "W"]
    assert _column(result, "address_pincode") == ["700019", "700001"]
    assert _column(result, "address_city") == ["KOLKATA", "KOLKATA"]
    assert _column(result, "landline_no") == [None, "23456789"]


def test_somebody_working_at_home_keeps_the_home_address() -> None:
    form = [*HOME, ("", "Address 1", "12 LAKE ROAD EAST"), *HOME[2:]]
    report: Texts = [("", "Office address with PIN #", "12 Lake Road, Green Park")]
    result = _build(("application_form", form), ("verification_report", report))
    assert result.rows[0]["address_line1"].value == "12"
    assert result.rows[0]["address_type"].value == "H"
    assert result.rows[0]["address_pincode"].value == "700019"


def test_a_pin_of_another_state_gives_way_to_one_that_fits() -> None:
    form = [*HOME[:3], ("Contact Details", "PIN Code", "400019"), HOME[3]]
    cell = _build(("application_form", form)).rows[0]["address_pincode"]
    assert cell.value == "700019" and cell.status is FieldStatus.NEEDS_REVIEW
    # Nothing that fits was read: the reading stays, with a warning.
    only = _build(("application_form", form[:4])).rows[0]["address_pincode"]
    assert only.value == "400019" and "ANOTHER STATE" in (only.reason or "")


def test_state_and_city_follow_from_the_pin() -> None:
    form = [HOME[0], ("Contact Details", "PIN Code", "600 017")]
    row = _build(("application_form", form)).rows[0]
    assert row["address_pincode"].value == "600017"
    assert (row["address_state"].value, row["address_city"].value) == (
        "Tamil Nadu",
        "Chennai",
    )
    assert row["address_state"].status is FieldStatus.NEEDS_REVIEW


def test_a_postal_zone_in_the_address_gives_the_pin() -> None:
    zone: Texts = [("", "Residence address", "5 Hill Street, Kolkata - 29")]
    row = _build(("application_form", zone)).rows[0]
    assert row["address_pincode"].value == "700029"
    # "Ch" alone may be another city: without Chennai anywhere it says nothing.
    short: Texts = [("", "Residence address", "5 Hill Street, Ch-17")]
    assert _build(("application_form", short)).rows[0]["address_pincode"].value is None


def test_the_landmark_joins_the_last_address_line() -> None:
    form = [*HOME, ("Contact Details", "Address 3", "OLD TOWN")]
    form.append(("Contact Details", "Landmark", "NEAR CLOCK TOWER"))
    row = _build(("application_form", form)).rows[0]
    assert row["address_line3"].value == "OLD TOWN, NEAR CLOCK TOWER"


def test_the_last_line_does_not_repeat_another_column() -> None:
    form = [*HOME, ("Contact Details", "Address 3", "GREEN PARK")]
    assert _build(("application_form", form)).rows[0]["address_line3"].value is None
    form[-1] = ("Contact Details", "Address 3", "KOLKATA")
    assert _build(("application_form", form)).rows[0]["address_line3"].value is None


def test_a_value_on_two_pages_is_confirmed_without_a_second_reader() -> None:
    pin: Texts = [("", "Residence address with pin code", "700019")]
    pages = [("application_form", HOME), ("verification_report", pin)]
    cell = _build(*pages).rows[0]["address_pincode"]
    assert cell.status is FieldStatus.CONFIRMED
    unsure = _build(*pages, sure=0.6).rows[0]["address_pincode"]
    assert unsure.status is FieldStatus.NEEDS_REVIEW
    once = _build(pages[0]).rows[0]["address_pincode"]
    assert once.status is FieldStatus.NEEDS_REVIEW


def test_constitution_is_read_or_the_usual_value() -> None:
    person: Texts = [("", "Applicant Name", "TESTY SAMPLEMAN"), ("", "Gender", "M")]
    row = _build(("application_form", person)).rows[0]
    assert row["constitution"].value == "Individual"
    assert row["constitution"].status is FieldStatus.NEEDS_REVIEW
    assert row["customer_type"].value == "Borrower"
    firm: Texts = [*person, ("Unit Details", "Constitution", "Partnership")]
    written = _build(("application_form", firm)).rows[0]["constitution"]
    assert written.value == "Partnership Firm"


def test_a_column_named_in_leave_empty_is_not_written() -> None:
    form: Texts = [("", "Nature of Business", "Toy shop")]
    row = _build(("application_form", form)).rows[0]
    assert row["business_type"].value == "Toy shop"
    template = TEMPLATE.model_copy(update={"leave_empty": ["business_type"]})
    row = _build(("application_form", form), template=template).rows[0]
    assert row["business_type"].value is None


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("033 2345678923456789", "033 23456789"),
        ("032 23456789 / 23456789 / 23456789", "23456789"),
        ("23456789 2345 6780", "23456789"),
        ("033 23456789 2BSB11 BB7", "033 23456789"),
        ("23456789", None),
        ("033 23456789", None),
        ("2345678923456780123", None),
        ("9876543210", None),
        ("NA", None),
    ],
)
def test_first_whole_landline(text: str, number: str | None) -> None:
    assert plain_landline(text) == number


def test_pin_areas() -> None:
    assert state_of_pin("700019") == "West Bengal"
    assert state_of_pin("403001") == "Goa"
    assert state_of_pin("160017") is None and is_pin_area("160017")
    assert not is_pin_area("550033")
