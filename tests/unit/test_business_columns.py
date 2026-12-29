"""Which business column an answer goes to: decided by the answer and its box."""

import pytest

from torus.config import load_config
from torus.readers.general_vlm.transcription import fields_for_item
from torus.service.readings import readable_fields


@pytest.mark.parametrize(
    ("label", "value", "column"),
    [
        ("Main Business", "Toy shop", "business_type"),
        ("Industry/Sector", "Toy making", "business_type"),
        ("Line of Business/Activity", "Toy repair", "business_type"),
        ("Main Business", "Retail", "business_category"),
        ("Nature of Business", "MICRO", "business_category"),
        ("Main Business", "Retail toy shop", "business_type"),
    ],
)
def test_answer_reaches_its_business_column(
    label: str, value: str, column: str
) -> None:
    fields = readable_fields(load_config().template("deb_v1"))
    assert [f.key for f in fields_for_item(label, value, fields)] == [column]


def test_group_word_beside_another_known_label_is_not_a_category() -> None:
    fields = readable_fields(load_config().template("deb_v1"))
    assert [f.key for f in fields_for_item("Gender", "Small", fields)] == ["gender"]
