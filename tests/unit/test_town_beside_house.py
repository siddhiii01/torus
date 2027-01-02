"""An empty town, and a paper that names it beside the same house number (synthetic)."""

from __future__ import annotations

from difflib import SequenceMatcher
from types import SimpleNamespace
from typing import Any, cast

import pytest

from torus.core.models import BBox, TranscribedText
from torus.readers.general_vlm.transcription import compact_text
from torus.service.home_places import _place_in_line, _town_beside_this_house

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)


def _text(value: str, key: str, sure: float) -> TranscribedText:
    return TranscribedText(
        section="",
        label="",
        value=value,
        piece=PIECE,
        model_confidence=sure,
        asked_field=key,
    )


@pytest.mark.parametrize(
    ("door", "other_town", "found"),
    [
        ("Dr. 28/144-2", "SAMPLEPATNAM", "SAMPLEPATNAM"),  # one digit misread
        ("7/3 Other Street", "SAMPLEPATNAM", None),  # another house
        ("Dr. 28/144-2", "OTHERPUR", None),  # only one paper names the town
    ],
)
def test_town_of_the_paper_with_this_house(
    door: str, other_town: str, found: str | None
) -> None:
    town = _text("SAMPLEPATNAM", "address_city", 0.95)
    other = _text(other_town, "address_city", 0.95)
    put: dict[str, str] = {}
    home = SimpleNamespace(
        parts=SimpleNamespace(lines=["address_line1"], city="address_city"),
        value=lambda key: "D.No.29/144-2",
        pages=[(3, [_text(door, "address_line1", 0.62), town]), (5, [other])],
        alike=lambda a, b: SequenceMatcher(
            None, compact_text(a), compact_text(b)
        ).ratio(),
        put=lambda key, value, place: put.update({key: value}),
    )
    towns = [(3, town, town.value), (5, other, other.value)]
    _town_beside_this_house(cast(Any, home), towns)
    assert put.get("address_city") == found


@pytest.mark.parametrize(
    ("label", "found"), [("Place", "Q.R. SAMPLUR"), ("Branch", None)]
)
def test_a_place_that_an_address_line_repeats(label: str, found: str | None) -> None:
    place = _text("Q.R. SAMPLUR (Q01)", "address_line1", 0.99)
    place = place.model_copy(update={"label": label})
    put: dict[str, str] = {}
    home = SimpleNamespace(
        parts=SimpleNamespace(lines=["address_line1"], city="address_city"),
        value=lambda key: "Q.R.Sampler Colony",
        pages=[(3, [place])],
        alike=lambda a, b: SequenceMatcher(
            None, compact_text(a), compact_text(b)
        ).ratio(),
        put=lambda key, value, where: put.update({key: value}),
    )
    _place_in_line(cast(Any, home))
    assert put.get("address_city") == found
