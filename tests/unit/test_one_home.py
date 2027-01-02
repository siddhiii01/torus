"""Every part of the home address in its own cell. Invented data."""

from __future__ import annotations

from typing import Any

from tests.unit.test_misfits import Answer
from tests.unit.test_proof import _name, _row
from tests.unit.test_second_look_asked import _look, _text
from torus.config import load_config
from torus.core.models import BBox, TranscribedText
from torus.readers.general_vlm.second_look import NOT_VISIBLE, READ, SecondAnswer
from torus.service.readings import SavedPage
from torus.service.second_look import missing_landmarks

NAME = _name("ASHA TESTAMMA")
DEB = load_config().template("deb_v1")


def _home(*cells: tuple[str, str, float], section: str = "Address") -> list[Answer]:
    return [(section, "", text, f"address_{key}", sure) for key, text, sure in cells]


def test_the_address_of_most_papers_beats_that_of_one() -> None:
    whole = "No. 77, Lotus Garden Main Road, Lake Area, MYSORE - 11"
    papers = [
        ("promissory_note", [NAME, ("", "Address", whole, "address_line1", 0.05)])
        for _ in range(4)
    ]
    typed = "NO.77, LOTUS GARDEN MAIN ROAD, LAKE AREA, MYSORE Dist. : MYSORE, Karnataka"
    row = _row(
        (
            "loan_agreement",
            [
                NAME,
                *_home(
                    ("line1", "Sample High School", 0.6), ("line2", "Hill Road", 1.0)
                ),
            ],
        ),
        *papers,
        ("application_form", [NAME, ("", "Insured", typed, "address_line1", 1.0)]),
    )
    assert row["address_line1"] == "77"
    assert row["address_line2"] == "LOTUS GARDEN MAIN ROAD"
    assert row["address_line3"] == "LAKE AREA"
    assert row["address_state"] == "Karnataka"


def test_the_town_stands_with_the_pin_code_and_the_area_before_it() -> None:
    row = _row(
        (
            "sanction_letter",
            [
                NAME,
                *_home(
                    ("line1", "No.5", 1.0),
                    ("line2", "Lotus Lane", 1.0),
                    ("city", "Lakeside,", 1.0),
                    ("city", "Chennai 600 005.", 1.0),
                ),
            ],
        )
    )
    assert (row["address_line3"], row["address_city"]) == ("Lakeside", "Chennai")


def test_street_and_area_are_not_written_twice() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *_home(
                    ("line1", "7/1", 1.0),
                    ("line2", "LOTUS STREET, LAKE AREA, HILLSIDE", 1.0),
                    ("line3", "Lake Area, Hillside, Town", 1.0),
                ),
            ],
        )
    )
    assert row["address_line2"] == "LOTUS STREET"
    assert row["address_line3"] == "LAKE AREA, HILLSIDE"


HOME = "Current Residence"
FORM = [
    _text("address_line1", "18", 1.0, label="Address 1", section=HOME),
    _text(
        "address_line3",
        "LAKE AREA",
        1.0,
        label="Address 3",
        section=HOME,
    ),
    _text("address_pincode", "600001", 1.0, label="PIN", section=HOME),
]


def _third(page: SavedPage) -> list[str]:
    return [t.value for t in page.texts if t.label == "Landmark"]


def test_a_landmark_that_was_not_returned_is_asked_for() -> None:
    page, asked = _look(*FORM, answer=SecondAnswer(READ, "NR TRAM DEPOT", 0.6))
    assert [q.label for q in asked] == ["Landmark"]
    assert asked[0].section == "Current Residence"
    assert _third(page) == ["NR TRAM DEPOT"]


def test_no_landmark_is_made_up() -> None:
    replies: list[Any] = [
        SecondAnswer(NOT_VISIBLE),
        SecondAnswer(READ, "LAKE AREA", 1.0),
        SecondAnswer(READ, "NR TRAM DEPOT", 0.3),
    ]
    assert all(_third(_look(*FORM, answer=reply)[0]) == [] for reply in replies)


def test_a_landmark_that_is_there_is_not_asked_for() -> None:
    there = TranscribedText(
        section=HOME,
        label="Landmark",
        value="NR TRAM DEPOT",
        piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.3),
        asked_field="address_line3",
        model_confidence=1.0,
    )
    page = SavedPage(index=0, page_type="application_form", texts=[*FORM, there])
    assert missing_landmarks(page, DEB) == []
