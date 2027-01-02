"""Surer readings of the name, the town and the mobile (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.service.surer_readings import surer_readings

TEMPLATE = load_config().template("deb_v1")
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
NAME, TOWN, PHONE = "person_name", "address_city", "mobile_no"
Page = tuple[int, list[TranscribedText]]


def _text(value: str, key: str, sure: float, label: str = "") -> TranscribedText:
    return TranscribedText(
        label=label, value=value, piece=PIECE, model_confidence=sure, asked_field=key
    )


def _cell(key: str, value: str | None, page: int = 0, reason: str = "") -> FieldValue:
    from torus.core.models import Evidence

    shown = Evidence(region_id="r", page_index=page, bbox=PIECE)
    return FieldValue(
        column_key=key,
        value=value,
        status=FieldStatus.NEEDS_REVIEW if value else FieldStatus.NOT_FOUND,
        confidence=0.0,
        evidence=[shown] if value else [],
        reason=reason or None,
    )


def _after(cell: FieldValue, *pages: Page) -> FieldValue:
    (row,) = surer_readings([{cell.column_key: cell}], pages, TEMPLATE)
    return row[cell.column_key]


def test_an_unsure_name_takes_the_surer_spelling() -> None:
    new = _after(
        _cell(NAME, "T. Examplraj"),
        (0, [_text("T. Examplraj", NAME, 0.2)]),
        (1, [_text("T. Examplearaj s/o Samplan", NAME, 0.72, "From (Borrower)")]),
    )
    assert new.value == "T. Examplearaj"
    assert new.status is FieldStatus.NEEDS_REVIEW
    assert "T. Examplraj" in (new.reason or "")


@pytest.mark.parametrize(
    ("first", "other", "label"),
    [
        (0.9, "T. Examplearaj", "Name"),  # read surely: stays
        (0.2, "T. Examplearaj", "Guarantor"),  # somebody else's heading
        (0.2, "K. Modelli", "Name"),  # another person
        (0.2, "Examplraj T", "Name"),  # the same spelling
    ],
)
def test_a_name_stays_without_a_better_reading(
    first: float, other: str, label: str
) -> None:
    pages: list[Page] = [
        (0, [_text("T. Examplraj", NAME, first)]),
        (1, [_text(other, NAME, 0.95, label)]),
    ]
    assert _after(_cell(NAME, "T. Examplraj"), *pages).value == "T. Examplraj"


@pytest.mark.parametrize("title", ["Mr/Mrs/Ms ", "Sri / Smt. ", "Mr. "])
def test_a_printed_title_is_not_part_of_the_name(title: str) -> None:
    pages: list[Page] = [
        (0, [_text("T. Examplraj", NAME, 0.2)]),
        (1, [_text(f"{title}T. Examplearaj", NAME, 0.9, "Name")]),
    ]
    assert _after(_cell(NAME, "T. Examplraj"), *pages).value == "T. Examplearaj"


def test_a_town_by_sound_gives_way_to_one_on_several_pages() -> None:
    by_sound = _cell(TOWN, "Maatiripuram", reason="READ AS: మాదిరిపురం")
    clear: list[Page] = [(n, [_text("SAMPLEPUR", TOWN, 0.97)]) for n in (1, 2, 3)]
    assert _after(by_sound, *clear).value == "SAMPLEPUR"
    assert _after(by_sound, *clear[:2]).value == "Maatiripuram"
    assert _after(_cell(TOWN, "Otherpur"), *clear).value == "Otherpur"


def test_a_mobile_with_a_name_behind_it_is_kept() -> None:
    def read(value: str, label: str) -> str | None:
        text = _text(value, PHONE, 0.8, label)
        return _after(_cell(PHONE, None), (0, [text])).value

    assert read("9000000001 (Samplan)", "Phone No.") == "9000000001"
    assert read("900000001 (Samplan)", "Phone No.") is None
    assert read("9000000001 (Samplan)", "Guarantor's Phone No.") is None
