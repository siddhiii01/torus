"""A printed label that the model gave as the heading (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, TranscribedText
from torus.readers.general_vlm.transcription import fields_for_text

TEMPLATE = load_config().template("deb_v1")


def _fields(section: str, label: str, value: str, key: str) -> list[str]:
    text = TranscribedText(
        section=section,
        label=label,
        value=value,
        piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4),
        model_confidence=0.95,
        asked_field=key,
    )
    return [field.key for field in fields_for_text(text, TEMPLATE.scored_fields())]


@pytest.mark.parametrize("heading", ["S.B. No.", "SB A/c No", "SB Account No."])
def test_a_savings_heading_stands_for_the_label(heading: str) -> None:
    found = _fields(heading, "", "123456780", "savings_account_no")
    assert "savings_account_no" in found


@pytest.mark.parametrize("heading", ["", "Account No.", "Small Business No"])
def test_another_heading_does_not(heading: str) -> None:
    found = _fields(heading, "", "123456780", "savings_account_no")
    assert "savings_account_no" not in found


def test_the_months_of_repayment_are_no_interest_rate() -> None:
    assert "roi" not in _fields("Repayment schedule", "Repayable in", "36", "roi")
