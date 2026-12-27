"""Wide checks catch text in the wrong column, and never repair it."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import ValidationContext
from torus.readers.general_vlm.transcription import fields_for_item, fields_for_label
from torus.validate.registry import run_validators


@pytest.mark.parametrize(
    ("name", "good", "bad"),
    [
        (
            "plain_name",
            ["JANE DOE", "A. O'Neil", "Unit 7 Traders"],
            ["9000000001", "J"],
        ),
        ("gender", ["M", "Female", " f "], ["Married", "12"]),
        ("place_name", ["PUNE", "Navi Mumbai"], ["411001", "Pune 411001"]),
        ("address_text", ["4/2", "1 LAKE ROAD"], ["--", "a@b.com", "9000000001"]),
        ("std_code", ["020", "22", "02112"], ["9000000001", "PUNE"]),
        ("cin", ["U12345MH2001PTC123456"], ["U12345", "12345UMH2001PTC123456"]),
        ("ration_card", ["AB 123456"], ["ABCDEF", "12"]),
        ("interest_rate", ["12.5%", "Base rate + 2%"], ["Monthly", "1200"]),
        ("short_text", ["Term loan"], ["12", "-"]),
    ],
)
def test_check(name: str, good: list[str], bad: list[str]) -> None:
    ctx = ValidationContext(column_key="c")
    for value in good:
        assert run_validators([name], value, ctx)[0].passed, value
    for value in bad:
        result = run_validators([name], value, ctx)[0]
        assert not result.passed, value
        assert value not in (result.message or "")


def test_every_column_read_from_a_page_has_a_label_and_a_check() -> None:
    template = load_config().template("deb_v1")
    read = [
        f
        for f in template.scored_fields()
        if f.look_in and f.derived is None and f.duplicate_of is None
    ]
    assert [f.key for f in read if not f.validators] == []
    assert [f.key for f in read if not f.synonyms] == []


def test_new_labels_reach_their_own_column_only() -> None:
    template = load_config().template("deb_v1")
    fields = [f for f in template.scored_fields() if f.look_in]

    def keys(label: str) -> list[str]:
        return [f.key for f in fields_for_label(label, fields)]

    assert keys("Mobile No.") == ["mobile_no"]
    assert keys("Mobile 2") == ["mobile_no_2"]
    assert keys("Alternate Mobile No") == ["mobile_no_1"]
    assert keys("Alternate Contact No.") == ["random_contact_no"]
    found = fields_for_item("Reg. details", "U12345MH2001PTC123456", fields)
    assert [f.key for f in found] == ["cin"]
