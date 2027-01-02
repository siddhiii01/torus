"""Each printed address row of a form stands in its own line (synthetic values)."""

from __future__ import annotations

import pytest

from tests.unit.test_misfits import Answer
from tests.unit.test_proof import _name, _row

NAME = _name("ASHA TESTAMMA")
HOME = "Current Residence"


def _form(*rows: tuple[str, str, str]) -> dict[str, str | None]:
    answers: list[Answer] = [
        (HOME, label, value, key, 0.95) for label, value, key in rows
    ]
    return _row(("application_form", [NAME, *answers]))


@pytest.mark.parametrize("comma", ["", ","])
def test_every_row_and_the_landmark_in_its_own_line(comma: str) -> None:
    row = _form(
        ("Address 1", f"51/9{comma} LOTUS STREET", "address_line1"),
        ("Address 2", "SAMPLE EXTENSION", "address_line2"),
        ("Address 3", "TESTPURAM", "address_line3"),
        ("Landmark", "NEAR LAKE PARK", "address_line3"),
    )
    assert row["address_line1"] == f"51/9{comma} LOTUS STREET"
    assert row["address_line2"] == "SAMPLE EXTENSION"
    assert row["address_line3"] == "TESTPURAM, NEAR LAKE PARK"


def test_the_second_row_does_not_slip_into_the_third_line() -> None:
    row = _form(
        ("Address 1", "51/9 LOTUS STREET", "address_line1"),
        ("Address 2", "SAMPLE EXTENSION", "address_line2"),
        ("Landmark", "NEAR LAKE PARK", "address_line3"),
    )
    assert row["address_line1"] == "51/9 LOTUS STREET"
    assert row["address_line2"] == "SAMPLE EXTENSION"
    assert row["address_line3"] == "NEAR LAKE PARK"


def test_an_address_written_as_one_text_still_starts_with_the_door_number() -> None:
    row = _form(("Address", "51/9, LOTUS STREET, TESTPURAM", "address_line1"))
    assert row["address_line1"] == "51/9"
