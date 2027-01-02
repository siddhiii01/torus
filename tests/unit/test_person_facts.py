"""Gender, constitution and customer type of a person (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1")
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
Text = tuple[str, str | None]


def _row(*texts: Text, name: str = "R. SYNTHAMMA") -> dict[str, FieldValue]:
    every: list[Text] = [(name, "customer_name"), *texts]
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=1,
        owners=[PageOwner(page_index=0)],
        asked=True,
        pages=[
            SavedPage(
                index=0,
                page_type="loan_agreement",
                texts=[
                    TranscribedText(
                        section="Parties",
                        label="Name of the Borrower",
                        value=value,
                        piece=PIECE,
                        model_confidence=0.95,
                        asked_field=key,
                    )
                    for value, key in every
                ],
            )
        ],
    )
    return dict(rebuild(saved, TEMPLATE, config_hash="x", by_rule=True).rows[0])


@pytest.mark.parametrize(
    ("text", "gender"),
    [
        ("Smt. R Synthamma", "Female"),
        ("R. Synthamma W/o Modelan", "Female"),
        ("Mr. R. Synthamma", "Male"),
        ("R Synthamma s/o Modelan", "Male"),
        ("Mr / Mrs R. Synthamma", None),
        ("Smt. Other Person", None),
        ("K. Otherson S/o Modelan", None),
    ],
)
def test_gender_from_the_words_beside_the_own_name(
    text: str, gender: str | None
) -> None:
    cell = _row((text, None))["gender"]
    assert cell.value == gender
    if gender:
        assert cell.status is FieldStatus.NEEDS_REVIEW


def test_papers_that_differ_say_nothing() -> None:
    row = _row(("Smt. R Synthamma", None), ("R Synthamma s/o Modelan", None))
    assert row["gender"].value is None


def test_a_person_is_an_individual_and_the_borrower() -> None:
    row = _row()
    for key, usual in (("constitution", "Individual"), ("customer_type", "Borrower")):
        assert row[key].value == usual
        assert row[key].status is FieldStatus.NEEDS_REVIEW
        assert "PLEASE CHECK" in (row[key].reason or "")


def test_a_firm_is_no_individual() -> None:
    row = _row(name="SYNTHA ENTERPRISES")
    assert row["constitution"].value is None
    assert row["customer_type"].value == "Borrower"


def test_gender_from_a_relation_right_after_the_customers_name() -> None:
    assert _row(("W/o Modelan", "address_line1"))["gender"].value == "Female"
    apart = _row(("K. Otherson", None), ("W/o Modelan", "address_line1"))
    assert apart["gender"].value is None
