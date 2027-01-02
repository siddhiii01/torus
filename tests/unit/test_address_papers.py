"""The home address compared with the other papers (synthetic values)."""

from __future__ import annotations

from difflib import SequenceMatcher
from types import SimpleNamespace
from typing import Any, cast

import pytest

from torus.core.models import BBox, TranscribedText
from torus.readers.general_vlm.transcription import compact_text
from torus.service import address_papers as papers

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
ONE, TWO, THREE = "address_line1", "address_line2", "address_line3"
CITY, PIN = "address_city", "address_pincode"


def _text(
    value: str, key: str | None = None, sure: float = 1.0, section: str = ""
) -> TranscribedText:
    return TranscribedText(
        section=section,
        label="",
        value=value,
        piece=PIECE,
        model_confidence=sure,
        asked_field=key,
    )


def _home(
    cells: dict[str, str], *pages: list[TranscribedText], sure: float = 0.3
) -> Any:
    def put(key: str, value: str, _place: object) -> None:
        cells[key] = value

    return cast(
        Any,
        SimpleNamespace(
            parts=SimpleNamespace(lines=[ONE, TWO, THREE], city=CITY, pin=PIN),
            template=SimpleNamespace(same_person_names=["customer_name"]),
            pages=list(enumerate(pages)),
            row={k: SimpleNamespace(reason=None) for k in (ONE, TWO, THREE, CITY)},
            value=lambda key: cells.get(key, ""),
            sure=lambda key: sure,
            page=lambda key: 0,
            door=lambda key: "10" if cells.get(key, "").startswith("10") else None,
            put=put,
            clear=lambda key: cells.pop(key, None),
            alike=lambda a, b: SequenceMatcher(
                None, compact_text(a), compact_text(b)
            ).ratio(),
        ),
    )


@pytest.mark.parametrize(
    ("label", "value", "wrong"),
    [
        ("HEAD OFFICE", "66, Sample Salai, Testnai 600 001", True),
        ("in favour of Sample Bank", "66, Sample Salai", True),
        ("", "account as on", True),
        ("Address", "12 Lotus Street", False),
    ],
)
def test_the_banks_own_address(label: str, value: str, wrong: bool) -> None:
    assert papers.not_the_customers(label, "", value) is wrong


def test_the_address_typed_on_a_paper_beats_an_unreadable_form() -> None:
    def lines(number: str) -> dict[str, str]:
        cells = {TWO: "LASPOT NADAR"}
        typed = [
            _text(v, section="Your Name & Address")
            for v in (number, "SAMPLE PURI", "LAJPOT NAGAR", "110099")
        ]
        papers._typed_block(_home(cells, [_text("265/1 GAMRI", ONE, 0.1)], typed))
        return cells

    assert lines("NO-266/12")[ONE] == "NO-266/12"
    assert lines("NO-266/12")[TWO] == "SAMPLE PURI, LAJPOT NAGAR"
    assert lines("NO-266/12")[PIN] == "110099"
    assert ONE not in lines("NO-41")  # another house


def test_a_misread_town_is_no_area() -> None:
    cells = {THREE: "Mayladural", CITY: "Mayilduthural"}
    papers._town_misread_as_area(_home(cells, [_text("Mayladural", THREE, 0.4)]))
    assert THREE not in cells


def test_the_town_beside_the_customers_name() -> None:
    def town(section: str) -> str | None:
        cells = {"customer_name": "ASHA TESTAMMA"}
        place = _text("SAMPLEPATNAM", CITY)
        own = [
            _text("ASHA TESTAMMA", "customer_name", section="i"),
            _text("SAMPLEPATNAM", CITY, section=section),
        ]
        papers._town_of_most_papers(_home(cells, [place], [place], own))
        return cells.get(CITY)

    assert town("i") == "SAMPLEPATNAM"
    assert town("") is None  # only the places where papers were signed


def test_a_handwritten_area_is_spelled_as_typed() -> None:
    cells = {ONE: "10", TWO: "9TH CROSS, SAMPLE NAGAR", THREE: "HAGADERE, OPP SCHOOL"}
    slip = [_text("NO.10, 9TH CROSS, SAMPLE NAGAR, LAGGERE- 560 099", CITY)]
    papers._typed_spelling(_home(cells, slip, slip))
    assert cells[THREE] == "LAGGERE, OPP SCHOOL"
