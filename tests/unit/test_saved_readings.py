"""From saved readings to rows, rule-filled columns and Excel (synthetic values)."""

from __future__ import annotations

from pathlib import Path

import pytest

from torus.cli import main
from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.errors import IngestError
from torus.core.models import BBox, ExtractionResult, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
Texts = list[tuple[str, str, str]]
FORM: Texts = [
    ("", "Name of the Applicant", "JANE DOE"),
    ("", "Gender", "F"),
    ("Residence", "Address 1", "1 LAKE ROAD"),
    ("Residence", "City", "PUNE"),
    ("Residence", "PIN Code", "411001"),
    ("Residence", "Tel. No.", "2345678"),
    ("Office", "Address 1", "9 MILL LANE"),
    ("Office", "Address 3", "DOCKS"),
]
CARD: Texts = [
    ("", "", "ELECTION COMMISSION"),
    ("", "", "ABC1234567"),
    ("", "Address", "77 Hill Street Old Town Nashik 422001"),
]


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    return load_config().template("deb_v1")


def _saved(*pages: tuple[str, Texts], stem: str = "scan") -> SavedReadings:
    return SavedReadings(
        file_stem=stem,
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=i) for i in range(len(pages))],
        pages=[
            SavedPage(
                index=i,
                page_type=kind,
                doubtful=kind == "checklist",
                texts=[
                    TranscribedText(section=s, label=k, value=v, piece=PIECE)
                    for s, k, v in texts
                ],
            )
            for i, (kind, texts) in enumerate(pages)
        ],
    )


def _build(
    template: TemplateConfig, *pages: tuple[str, Texts], stem: str = "scan"
) -> ExtractionResult:
    return rebuild(_saved(*pages, stem=stem), template, config_hash="c")


def _column(result: ExtractionResult, key: str) -> list[str | None]:
    return [row[key].value for row in result.rows]


def test_home_card_and_office_each_get_a_row(template) -> None:
    report: Texts = [("", "OFFICE #", "7654321")]
    result = _build(
        template,
        ("application_form", FORM),
        ("id_card", CARD),
        ("verification_report", report),
    )
    assert _column(result, "address_type") == ["H1", "H2", "W"]
    assert _column(result, "address_source") == [
        "Application form",
        "Voter id",
        "Application form",
    ]
    # The PIN written inside the address on the card belongs to the card's row.
    assert _column(result, "address_pincode") == ["411001", "422001", None]
    # The office phone was printed on another page: still the office row.
    assert _column(result, "landline_no") == ["2345678", None, "7654321"]
    assert _column(result, "customer_name") == ["JANE DOE"] * 3
    assert _column(result, "gender") == ["Female"] * 3
    assert _column(result, "voter_id") == ["ABC1234567", None, None]
    assert _column(result, "source_of_voterid_kyc_id")[0] == "Voter id"
    assert _column(result, "remark")[1] == "Address"


def test_card_with_the_home_address_adds_no_row(template) -> None:
    card: Texts = [("", "Address", "1 Lahe Rood near temple Pune 411001")]
    result = _build(template, ("application_form", FORM[:5]), ("id_card", card))
    assert _column(result, "address_type") == ["H"]


def test_neighbour_house_with_the_same_pin_is_another_address(template) -> None:
    card: Texts = [("", "Address", "4/2 Station Colony East Pune 411001")]
    result = _build(template, ("application_form", FORM[:5]), ("id_card", card))
    assert len(result.rows) == 2


def test_only_address_on_a_card_stays_on_the_first_row(template) -> None:
    result = _build(template, ("id_card", CARD))
    assert len(result.rows) == 1
    assert _column(result, "address_type") == ["H"]


def test_loan_papers_fill_the_document_columns(template) -> None:
    ticket: Texts = [
        ("SANCTION TICKET", "Rate of Interest", "12.5%"),
        ("", "Sanction Date", "01/02/2012"),
    ]
    result = _build(
        template,
        ("application_form", FORM),
        ("sanction_letter", ticket),
        ("promissory_note", [("", "Place", "PUNE")]),
    )
    row = result.rows[0]
    assert row["sanction_ticket"].value == "ST"
    assert row["page_no_of_roi"].value == "2(ST)"
    assert row["dpn"].value == "Yes" and row["agreement_of_loan"].value == "No"
    assert row["agreement_of_loan"].status is FieldStatus.NEEDS_REVIEW


def test_unknown_sanction_paper_goes_to_review(template) -> None:
    result = _build(template, ("sanction_letter", [("", "Place", "PUNE")]))
    ticket = result.rows[0]["sanction_ticket"]
    assert ticket.value is None and ticket.status is FieldStatus.NEEDS_REVIEW


@pytest.mark.parametrize(
    ("stem", "expected"), [("1111222233334444", "1111222233334444"), ("S0001", None)]
)
def test_file_name_is_the_loan_number_only_when_all_digits(
    template, stem: str, expected: str | None
) -> None:
    result = _build(template, ("application_form", FORM), stem=stem)
    values = _column(result, "bank_lan") + _column(result, "bank_lan_dup")
    assert set(values) == {expected}


def test_second_mobile_needs_to_be_valid_and_clearly_different(template) -> None:
    form: Texts = [
        ("a", "Mobile", "9876543210"),
        ("b", "Mobile", "9876543210"),
        ("c", "Mobile", "9876543218"),  # the same number, one digit misread
        ("d", "Mobile", "9000000001"),
        ("e", "Mobile", "81230"),
        ("spouse", "Mobile", "8000000002"),
    ]
    row = _build(template, ("application_form", form)).rows[0]
    assert row["mobile_no"].value == "9876543210"
    assert row["mobile_no_1"].value == "9000000001"
    assert row["mobile_no_2"].value is None


def test_name_most_like_the_others_is_chosen(template) -> None:
    form: Texts = [
        ("a", "Name of the Applicant", "Company Seal"),
        ("b", "Applicant Name", "JANE DOE"),
        ("c", "Applicant Name", "JANF DOE"),
        ("d", "Applicant Name", "JANE D0E"),
    ]
    value = _build(template, ("application_form", form)).rows[0]["customer_name"]
    assert value.value == "JANE DOE" and value.status is FieldStatus.NEEDS_REVIEW
    assert "Company Seal" in (value.reason or "")


def test_checklist_values_never_reach_a_cell(template) -> None:
    result = _build(template, ("checklist", [("", "Mobile", "9876543210")]))
    value = result.rows[0]["mobile_no"]
    assert value.value is None and "9876543210" in (value.reason or "")


def test_rebuild_command_writes_every_column_outcome(tmp_path: Path, capsys) -> None:
    from openpyxl import load_workbook

    form: Texts = [*FORM, ("", "Pet", "CAT")]
    saved = _saved(("application_form", form), stem="scan")
    saved = saved.model_copy(
        update={"pages": [saved.pages[0].model_copy(update={"unread": True})]}
    )
    saved.save(tmp_path / "scan_readings.json")
    assert SavedReadings.load(tmp_path / "scan_readings.json") == saved
    assert main(["rebuild", str(tmp_path)]) == 0
    assert "JANE" not in capsys.readouterr().out
    book = load_workbook(tmp_path / "scan_output.xlsx")
    rows = list(book["Torus Columns"].iter_rows(min_row=2, values_only=True))
    assert len(rows) == 2 * 73 and all(row[3] for row in rows)
    outcomes = {(row[0], row[1]): row[3] for row in rows}
    assert outcomes[(2, 2)] == "CLIENT DATA NEEDED"
    assert outcomes[(2, 6)] == "REVIEW"
    assert outcomes[(2, 41)] == "NOT FOUND IN PDF"
    left = [r[4] for r in book["Torus Unmatched"].iter_rows(values_only=True)]
    assert "CAT" in left and any("COULD NOT BE READ" in str(t) for t in left)


def test_broken_readings_file_is_refused_without_quoting_it(tmp_path: Path) -> None:
    path = tmp_path / "x_readings.json"
    path.write_text('{"file_stem": "SECRET"}', encoding="utf-8")
    with pytest.raises(IngestError) as caught:
        SavedReadings.load(path)
    assert "SECRET" not in str(caught.value)
