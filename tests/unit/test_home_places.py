"""Towns, areas and landmarks, each once and in its own cell. Invented data."""

from __future__ import annotations

from tests.unit.test_misfits import Answer
from tests.unit.test_one_home import _home
from tests.unit.test_proof import _name, _row, _rows

NAME = _name("ASHA TESTAMMA")


def test_a_street_of_two_overlapping_boxes_is_written_once() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *_home(
                    ("line1", "18", 1.0),
                    ("line2", "JADE MILL ROAD LAKESIDE", 0.9),
                    ("line2", "18-JADE MILL ROAD", 0.9),
                ),
            ],
        )
    )
    assert (row["address_line2"] or "").count("MILL") == 1


def test_a_residence_code_is_no_address_line() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *_home(("line1", "18", 1.0), ("line2", "Lotus Road", 1.0)),
                ("Address", "Residence code", "OWNED", "address_line3", 1.0),
            ],
        )
    )
    assert row["address_line3"] is None


def test_the_state_must_be_that_of_the_pin_code() -> None:
    other: Answer = ("Office", "State", "Maharashtra", "address_state", 1.0)
    bank: Answer = (
        "Address",
        "",
        "2/33 LOTUS DISTRICT TAMIL NADU 625001",
        "address_city",
        1.0,
    )
    row = _row(
        (
            "application_form",
            [
                NAME,
                *_home(
                    ("line1", "2/33", 1.0),
                    ("line2", "Lotus Road", 1.0),
                    ("pincode", "625001", 1.0),
                ),
            ],
        ),
        ("sanction_letter", [NAME, other]),
        ("bank_statement", [NAME, bank]),
    )
    assert (row["address_state"] or "").upper() == "TAMIL NADU"


def test_the_house_number_of_a_card_from_the_same_village() -> None:
    card: list[Answer] = [
        ("", "House No.", "1-77", "address_line1", 1.0),
        ("", "Street", "LAKEPURAM", "address_line2", 1.0),
    ]
    row = _row(
        (
            "application_form",
            [NAME, *_home(("line1", "Lakepuram", 0.9), ("line2", "Hill Colony", 1.0))],
        ),
        ("id_card", card),
    )
    assert row["address_line1"] == "1-77"


def test_a_misread_near_at_a_landmark() -> None:
    row = _row(
        (
            "application_form",
            [
                NAME,
                *_home(("line1", "18", 1.0), ("line2", "Lotus Road", 1.0)),
                ("Address", "Landmark", "NO LOTUS SALES OFFICE", "address_line3", 1.0),
            ],
        )
    )
    assert row["address_line3"] == "NR LOTUS SALES OFFICE"


def _boxes(own_pin: str, sure: float) -> dict[str, str | None]:
    state: Answer = ("Current Residence", "", "Tamil Nadu", "address_state", 1.0)
    office: Answer = ("City", "PIN Code", "MADURAI 625017", "address_pincode", 0.99)
    home = _home(
        ("line1", "18", 1.0),
        ("line2", "Lotus Road", 1.0),
        ("pincode", own_pin, sure),
        section="Current Residence",
    )
    return _row(("application_form", [NAME, *home, state, office]))


def test_the_pin_code_of_the_home_box_beats_a_surer_one_of_the_office() -> None:
    assert _boxes("625048", 0.62)["address_pincode"] == "625048"


def test_an_unsure_foreign_or_nearly_equal_pin_code_does_not_win() -> None:
    assert _boxes("625048", 0.3)["address_pincode"] == "625017"  # hardly read
    assert _boxes("400048", 0.62)["address_pincode"] == "625017"  # another state
    assert _boxes("625011", 0.62)["address_pincode"] == "625017"  # one digit apart


def _card(address: str, *more: Answer) -> dict[str, str | None]:
    parts = ("line1", "line2", "line3", "city", "pincode")
    card: list[Answer] = [
        ("Address", "Address", address, f"address_{part}", 0.7) for part in parts
    ]
    rows = _rows(
        (
            "application_form",
            [
                NAME,
                *_home(
                    ("line1", "18", 1.0),
                    ("line2", "Hill Road", 1.0),
                    ("city", "Madurai", 1.0),
                    ("pincode", "625001", 1.0),
                ),
            ],
        ),
        ("id_card", [NAME, *card, *more]),
    )
    return {key: cell.value for key, cell in rows[1].items()}


def test_the_town_of_a_card_stands_before_its_pin_code() -> None:
    issued: Answer = ("Place", "Place", "Salem", "address_city", 0.99)
    text = "17-2 Ward 13 lotus street Lakepuram (north) MADURAI - 625019"
    for more in ((), (issued,)):
        row = _card(text, *more)
        assert (row["address_city"], row["address_pincode"]) == ("MADURAI", "625019")
