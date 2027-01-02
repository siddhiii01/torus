"""Values that another paper shows more clearly (synthetic values)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, Evidence, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.service.other_papers import from_other_papers, without_others_ration_card

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
DOB, SAVINGS, BUSINESS = "dob", "savings_account_no", "business_type"
LOAN, SANCTION = "nature_of_facility_docs", "sanction_date"


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    return load_config().template("deb_v1")


def _text(
    value: str,
    label: str = "",
    section: str = "",
    key: str | None = None,
    sure: float = 1.0,
) -> TranscribedText:
    return TranscribedText(
        section=section,
        label=label,
        value=value,
        piece=PIECE,
        model_confidence=sure,
        asked_field=key,
    )


def _after(
    template: TemplateConfig,
    key: str,
    now: str | None,
    *pages: tuple[str, TranscribedText],
) -> FieldValue:
    seen = Evidence(region_id="r", page_index=99, bbox=PIECE)
    cell = FieldValue(
        column_key=key,
        value=now,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.0,
        evidence=[seen] if now else [],
    )
    papers = [
        SimpleNamespace(index=i, page_type=kind, texts=[text])
        for i, (kind, text) in enumerate(pages)
    ]
    return from_other_papers([{key: cell}], cast(Any, papers), template)[0][key]


@pytest.mark.parametrize(("pages", "expected"), [(3, "02/11/1998"), (2, "20/06/1968")])
def test_a_date_of_birth_on_three_pages(
    template: TemplateConfig, pages: int, expected: str
) -> None:
    births = [("other", _text("02-11-1998", "DoB"))] * pages
    father = ("other", _text("20-06-1968", "DATE OF BIRTH"))
    assert _after(template, DOB, "20/06/1968", father, *births).value == expected


def test_other_dates_are_no_date_of_birth(template: TemplateConfig) -> None:
    dates = [("other", _text("02-11-2018", "Date"))] * 4
    assert _after(template, DOB, "20/06/1968", *dates).value == "20/06/1968"


@pytest.mark.parametrize(
    ("now", "value", "expected"),
    [
        (None, "SB 912345678", "912345678"),
        (None, "TL 912345678", None),
        ("987654321", "SB 912345678", "987654321"),
    ],
)
def test_an_account_noted_on_the_sanction_paper(
    template: TemplateConfig, now: str | None, value: str, expected: str | None
) -> None:
    cell = _after(template, SAVINGS, now, ("sanction_letter", _text(value)))
    assert cell.value == expected


@pytest.mark.parametrize(
    ("now", "expected"), [("Doctor", "tea stall"), ("Cloth trading", "Cloth trading")]
)
def test_words_beside_others(template: TemplateConfig, now: str, expected: str) -> None:
    form = ("application_form", _text("Others (pls. specify) tea stall", key=BUSINESS))
    cell = _after(template, BUSINESS, now, form)
    assert cell.value == expected
    assert cell.status is FieldStatus.NEEDS_REVIEW


@pytest.mark.parametrize(
    ("other", "expected"),
    [("Basket Business", "Basket Business"), ("Cement Trading", "Baslet Busines")],
)
def test_a_clearer_spelling_on_two_pages(
    template: TemplateConfig, other: str, expected: str
) -> None:
    pages = [("bank_statement", _text(other))] * 2
    assert _after(template, BUSINESS, "Baslet Busines", *pages).value == expected


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("1. Bills discounted.", "DRI"),
        ("of goods........from time to time", "DRI"),
        ("Cash credit", "Cash credit"),
    ],
)
def test_a_printed_line_is_no_kind_of_loan(
    template: TemplateConfig, now: str, expected: str
) -> None:
    note = ("application_form", _text("DRI"))
    assert _after(template, LOAN, now, note).value == expected


@pytest.mark.parametrize(
    ("other", "expected"),
    [("Sanctioned under DRI", "DRI"), ("Sanctioned", "1. Bills discounted.")],
)
def test_a_faint_note_needs_a_second_page(
    template: TemplateConfig, other: str, expected: str
) -> None:
    pages = [
        ("application_form", _text("DRI", sure=0.1)),
        ("application_form", _text(other, sure=0.2)),
    ]
    assert _after(template, LOAN, "1. Bills discounted.", *pages).value == expected


@pytest.mark.parametrize(
    ("now", "text", "expected"),
    [
        ("12/04/07", _text("20.3.07", "DATE", key=SANCTION), "20/03/2007"),
        ("12/04/07", _text("20.3.06", "DATE", key=SANCTION), "12/04/07"),
        (None, _text("19.05.2007", "", "dated"), "19/05/2007"),
        (None, _text("19.05.2007", "dated", "Guarantee Agreement"), None),
    ],
)
def test_the_date_of_the_sanction_paper(
    template: TemplateConfig, now: str | None, text: TranscribedText, expected: str
) -> None:
    cell = _after(template, SANCTION, now, ("sanction_letter", text))
    assert cell.value == expected


def test_no_rows(template: TemplateConfig) -> None:
    assert from_other_papers([], [], template) == []


FORM = "application_form"


def _cell(key: str, value: str | None, page: int = 0) -> FieldValue:
    seen = Evidence(region_id="r", page_index=page, bbox=PIECE)
    return FieldValue(
        column_key=key,
        value=value,
        status=FieldStatus.NEEDS_REVIEW,
        confidence=0.5,
        evidence=[seen],
    )


def _pages(*pages: tuple[str, TranscribedText]) -> Any:
    return [
        SimpleNamespace(index=i, page_type=kind, texts=[text])
        for i, (kind, text) in enumerate(pages)
    ]


@pytest.mark.parametrize(("forms", "first"), [(2, "9000000002"), (1, "9000000001")])
def test_the_mobile_of_the_form_stays_first(
    template: TemplateConfig, forms: int, first: str
) -> None:
    row = {
        "mobile_no": _cell("mobile_no", "9000000001"),
        "mobile_no_1": _cell("mobile_no_1", "9000000002"),
    }
    pages = _pages(
        ("sanction_letter", _text("9000000001")),
        *[(FORM, _text("9000000002"))] * forms,
    )
    after = from_other_papers([row], pages, template)[0]
    assert after["mobile_no"].value == first
    assert {after["mobile_no"].value, after["mobile_no_1"].value} == {
        "9000000001",
        "9000000002",
    }


@pytest.mark.parametrize(
    ("asked", "expected"), [(None, "222333"), ("landline_no", "222838")]
)
def test_a_number_never_read_as_the_landline_does_not_replace_it(
    template: TemplateConfig, asked: str | None, expected: str
) -> None:
    row = {"landline_no": _cell("landline_no", "222838")}
    pages = _pages(
        (FORM, _text("222333", key="landline_no")),
        ("other", _text("222838", key=asked)),
    )
    # Two digits apart: a misreading, not another telephone.
    after = from_other_papers([row], pages, template)[0]
    assert after["landline_no"].value == expected


@pytest.mark.parametrize(
    ("on_card", "expected"), [("Suresh", None), ("Mohan", "AB0000001")]
)
def test_the_family_card_of_a_guarantor_is_not_the_borrowers(
    template: TemplateConfig, on_card: str, expected: str | None
) -> None:
    rows = [
        {
            "person_name": _cell("person_name", name),
            "ration_card": _cell("ration_card", card),
        }
        for name, card in (("Mohan", "AB0000001"), ("Suresh", None))
    ]
    pages = _pages(("id_card", _text(on_card, key="person_name")))
    after = without_others_ration_card(rows, pages, template)
    assert after[0]["ration_card"].value == expected
    assert len(after) == 2


def test_a_landline_does_not_get_its_std_code_back(template: TemplateConfig) -> None:
    row = {"landline_no": _cell("landline_no", "22223333")}
    pages = _pages((FORM, _text("044 22223333", key="landline_no")))
    after = from_other_papers([row], pages, template)[0]
    assert after["landline_no"].value == "22223333"
