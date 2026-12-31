"""The client's clean-up and business rules (synthetic values)."""

from __future__ import annotations

import pytest

from torus.config import load_config
from torus.core.models import (
    WORKED_OUT_LABEL,
    BBox,
    Evidence,
    FieldValue,
    TranscribedText,
)
from torus.core.types import FieldStatus
from torus.mapping.client_rules import apply_client_rules
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1")
BOX = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)


def _cell(key: str, value: str | None, label: str = "Printed label") -> FieldValue:
    source = Evidence(region_id=key, page_index=2, bbox=BOX, pdf_label=label)
    return FieldValue(
        column_key=key,
        value=value,
        status=FieldStatus.CONFIRMED if value else FieldStatus.NOT_FOUND,
        confidence=1.0 if value else 0.0,
        evidence=[source] if value else [],
    )


def _row(suggested: str = "", **values: str) -> dict[str, FieldValue]:
    """One row after the rules; ``suggested`` was worked out by the model."""
    row = {
        spec.key: _cell(
            spec.key,
            values.get(spec.key),
            WORKED_OUT_LABEL if spec.key == suggested else "Printed label",
        )
        for spec in TEMPLATE.scored_fields()
    }
    [done] = apply_client_rules([row], TEMPLATE)
    changed = [key for key in row if done[key] != row[key]]
    for key in changed:  # never surer than "a person must check it", and traceable
        assert done[key].status is FieldStatus.NEEDS_REVIEW
        assert done[key].evidence and done[key].reason
        if row[key].value:
            assert f"READ AS: {row[key].value}" in (done[key].reason or "")
    return done


def test_a_person_is_an_individual_whatever_was_read() -> None:
    row = _row(customer_name="SYNTHA MODEL", gender="Male", constitution="Corporate")
    assert row["constitution"].value == "Individual"
    row = _row(
        customer_name="SYNTHA M",
        person_name="M SYNTHA",
        dob="01/01/1974",
        constitution="Corporate",
    )
    assert row["constitution"].value == "Individual"


def test_a_firm_keeps_its_constitution() -> None:
    row = _row(customer_name="SAMPLE TOYS", constitution="Prop Firm")
    assert row["constitution"].value == "Prop Firm"
    row = _row(
        customer_name="SAMPLE TOYS",
        person_name="SYNTHA MODEL",
        gender="Male",
        constitution="Prop Firm",
    )
    assert row["constitution"].value == "Prop Firm"


@pytest.mark.parametrize(
    ("read", "written"),
    [
        ("SYNTHA M", "M SYNTHA"),
        ("SYNTHA M.", "M SYNTHA"),
        ("M SYNTHA", "M SYNTHA"),
        ("SYNTHA MODEL", "SYNTHA MODEL"),
        ("SYNTHA MODEL K", "SYNTHA MODEL K"),
        ("S M", "S M"),
    ],
)
def test_the_initial_comes_first(read: str, written: str) -> None:
    row = _row(customer_name=read, person_name=read)
    assert row["customer_name"].value == row["person_name"].value == written


@pytest.mark.parametrize(
    ("read", "written"),
    [
        ("12/3", "No 12/3"),
        ("7A Sample Lane", "No 7A Sample Lane"),
        ("No. 12", "No. 12"),
        ("Flat 3", "Flat 3"),
        # The number of a floor or street is not a house number.
        ("5th Main", "5th Main"),
        ("2nd Cross", "2nd Cross"),
    ],
)
def test_a_house_number_gets_its_word(read: str, written: str) -> None:
    assert _row(address_line1=read)["address_line1"].value == written


@pytest.mark.parametrize(
    ("read", "state", "written"),
    [
        ("N. Delhi", None, "New Delhi"),
        ("N Delhi", "Delhi", "New Delhi"),
        ("Chennnai", None, "Chennai"),
        ("Coimbatpre", "Tamil Nadu", "Coimbatore"),
        # Known names, and places that are close to nothing, stay as they are.
        ("Delhi", None, "Delhi"),
        ("Madras", None, "Madras"),
        ("SALEM", "Tamil Nadu", "SALEM"),
        ("Sampletown", "Tamil Nadu", "Sampletown"),
        ("Coimbatpre", None, "Coimbatpre"),
    ],
)
def test_a_city_one_letter_off_gets_its_known_name(
    read: str, state: str | None, written: str
) -> None:
    given = {"address_state": state} if state else {}
    assert _row(address_city=read, **given)["address_city"].value == written


@pytest.mark.parametrize(
    ("business", "industry", "category"),
    [
        ("Toy factory", "Manufacturing", "Small"),
        ("READYMADE GARMENTS SHOP", "Manufacturing", "Small"),  # the first line wins
        ("Dairy", "Agriculture", "Agri"),
        ("Toy shop", "Trading", "Retail"),
        ("Tailor", "Service Provider", "Small"),
        ("Toys", None, None),
    ],
)
def test_industry_and_category_follow_the_business(
    business: str, industry: str | None, category: str | None
) -> None:
    row = _row(business_type=business)
    assert row["business_industry_type"].value == industry
    assert row["business_category"].value == category


def test_a_written_industry_or_category_is_kept() -> None:
    row = _row(
        business_type="Toy factory",
        business_industry_type="Trading",
        business_category="Micro",
    )
    assert row["business_industry_type"].value == "Trading"
    assert row["business_category"].value == "Micro"


@pytest.mark.parametrize(
    ("industry", "written"),
    [
        ("HANDLOOM SECTOR", "Manufacturing"),
        ("Service", "Service Provider"),
        ("Toy sector", "Trading"),  # no word in it: the business decides
    ],
)
def test_a_written_industry_gets_the_clients_word(industry: str, written: str) -> None:
    row = _row(business_type="Toy shop", business_industry_type=industry)
    assert row["business_industry_type"].value == written


def test_the_word_list_goes_before_the_models_own_idea() -> None:
    row = _row(
        "business_industry_type",
        business_type="Toy shop",
        business_industry_type="Service Provider",
    )
    assert row["business_industry_type"].value == "Trading"
    assert row["business_category"].value == "Retail"


def test_the_category_follows_an_industry_without_a_business() -> None:
    row = _row(business_industry_type="Agriculture")
    assert row["business_category"].value == "Agri"


def test_the_rules_rest_while_only_written_is_on() -> None:
    row = {"address_line1": _cell("address_line1", "12/3")}
    strict = TEMPLATE.model_copy(update={"only_written": True})
    assert apply_client_rules([row], strict) == [row]


def test_a_rebuilt_file_has_the_rules_and_none_is_confirmed() -> None:
    form = [
        ("Name", "SYNTHA M", "customer_name"),
        ("Gender", "Male", "gender"),
        ("Nature of Business", "Toy shop", "business_type"),
    ]
    page = SavedPage(
        index=0,
        page_type="application_form",
        texts=[
            TranscribedText(
                section="Personal Details",
                label=label,
                value=value,
                piece=BOX,
                model_confidence=0.95,
                asked_field=key,
            )
            for label, value, key in form
        ],
    )
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=1,
        owners=[PageOwner(page_index=0)],
        asked=True,
        pages=[page],
    )
    [row] = rebuild(saved, TEMPLATE, config_hash="x", by_rule=True).rows
    expected = {
        "customer_name": "M SYNTHA",
        "constitution": "Individual",
        "customer_type": "Borrower",
        "business_type": "Toy shop",
        "business_industry_type": "Trading",
        "business_category": "Retail",
    }
    assert {key: row[key].value for key in expected} == expected
    for key in expected.keys() - {"business_type"}:
        assert row[key].status is FieldStatus.NEEDS_REVIEW, key
