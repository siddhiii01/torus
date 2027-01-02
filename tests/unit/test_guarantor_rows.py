"""A row of their own for guarantors and co-applicants (synthetic values)."""

from __future__ import annotations

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1")
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)
Answer = tuple[str, str, str, str | None, float]
BORROWER: Answer = ("", "Name of Borrower", "R. SYNTHAMMA", "customer_name", 0.95)


def _rows(
    *pages: list[Answer],
    template: TemplateConfig = TEMPLATE,
    borrower: Answer = BORROWER,
) -> list[dict[str, FieldValue]]:
    every = [[borrower], *pages]
    saved = SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(every),
        owners=[PageOwner(page_index=i) for i in range(len(every))],
        asked=True,
        pages=[
            SavedPage(
                index=index,
                page_type="loan_agreement",
                texts=[
                    TranscribedText(
                        section=section,
                        label=label,
                        value=value,
                        piece=PIECE,
                        model_confidence=sure,
                        asked_field=key,
                    )
                    for section, label, value, key, sure in answers
                ],
            )
            for index, answers in enumerate(every)
        ],
    )
    return [dict(row) for row in rebuild(saved, template, config_hash="x").rows]


def _names(rows: list[dict[str, FieldValue]]) -> list[str | None]:
    return [row["person_name"].value for row in rows[1:]]


def test_each_guarantor_gets_a_row_with_role_gender_and_address() -> None:
    rows = _rows(
        [
            ("Guarantor 1", "Name", "P. Testan", "person_name", 0.9),
            ("Guarantor 1", "Address", "S/o Samplan", "address_line1", 0.9),
            ("Guarantor 1", "Address", "12 Example Street", "address_line2", 0.9),
            ("Guarantor 2", "Name", "K. Modelli", "person_name", 0.8),
            ("Guarantor 2", "Address", "W/o Testan", "address_line1", 0.8),
        ]
    )
    assert _names(rows) == ["P. Testan", "K. Modelli"]
    one, two = rows[1:]
    assert one["customer_type"].value == two["customer_type"].value == "Guarantor"
    assert one["customer_name"].value == "R. SYNTHAMMA"
    assert (one["gender"].value, two["gender"].value) == ("Male", "Female")
    assert one["address_line1"].value == "12 Example Street"
    assert one["address_source"].value == "Agreement"
    assert two["address_line1"].value is None
    assert one["person_name"].status is FieldStatus.NEEDS_REVIEW


def test_the_borrowers_row_stays_as_it_was() -> None:
    page: list[Answer] = [("Guarantor 1", "Name", "P. Testan", "person_name", 0.9)]
    without = TEMPLATE.model_copy(update={"other_roles": {}})
    assert _rows(page)[0] == _rows(page, template=without)[0]
    assert len(_rows(page, template=without)) == 1


def test_a_numbered_list_runs_on_under_the_next_label() -> None:
    rows = _rows(
        [
            ("Guarantor", "", "① P. Testan s/o Samplan (Clerk", "person_name", 0.9),
            ("Guarantor", "", "② Modelli, w/o Samplan", "person_name", 0.4),
            ("Address", "", "③ Samplan s/o Oldname", "person_name", 0.35),
        ]
    )
    assert _names(rows) == ["P. Testan", "Modelli", "Samplan"]


def test_one_person_on_several_papers_is_one_row() -> None:
    rows = _rows(
        [("From (Guarantor)", "", "P. Testanna", "person_name", 0.6)],
        [("Guarantor 1", "Name", "Smt. P. Testana", "person_name", 0.9)],
    )
    assert _names(rows) == ["P. Testana"]


def test_a_hard_to_read_guarantor_is_confirmed_by_a_clear_paper() -> None:
    weak: Answer = ("Name of the Guarantor", "", "Testhanar", "person_name", 0.06)
    card: list[Answer] = [
        ("Particulars", "Name", "P. Testhanan", "person_name", 0.95),
        ("Particulars", "Address", "12 Example Street", "address_line1", 0.9),
    ]
    rows = _rows([weak], card)
    assert _names(rows) == ["P. Testhanan"]
    assert rows[1]["address_line1"].value == "12 Example Street"
    assert len(_rows([weak])) == len(_rows(card)) == 1


def test_a_whole_address_is_written_once_and_without_the_names() -> None:
    whole = "SRI TESTAN P., S/O SAMPLAN, EXAMPLE VILLAGE, SAMPLE TALUK"
    lines = [
        ("Guarantor 1", "Address", whole, f"address_line{n}", 0.9) for n in (1, 2, 3)
    ]
    rows = _rows([("Guarantor 1", "Name", "P. Testan", "person_name", 0.9), *lines])
    assert rows[1]["address_line1"].value == "EXAMPLE VILLAGE, SAMPLE TALUK"
    assert rows[1]["address_line2"].value is rows[1]["address_line3"].value is None


def test_a_guarantor_of_the_same_family_is_another_person() -> None:
    borrower: Answer = ("", "Borrower", "Testuri Synthamma", "customer_name", 0.95)
    guarantor: Answer = ("Guarantor", "", "Testuri Parthiban", "person_name", 0.9)
    assert _names(_rows([guarantor], borrower=borrower)) == ["Testuri Parthiban"]


def test_headings_that_say_nothing_make_no_row() -> None:
    signed = "Borrower's/Guarantor's Signature"
    both = "Name (Borrwer,Co-applicant,Gurantor)"
    rows = _rows(
        [
            (signed, "", "P. Testan", "person_name", 0.9),
            ("Signature/s of Guarantor/s", "", "K. Modelli", "person_name", 0.9),
            ("Family members of the guarantor", "Name", "Child", "person_name", 1.0),
            (both, "Name", "M. Cardholder", "person_name", 1.0),
            ("Guarantor", "", "SENIOR MANAGER", "person_name", 0.9),
            ("Name of the Guarantor", "", "CGTMSE", "person_name", 0.9),
            ("Guarantor 1", "Name", "R. Synthama", "person_name", 0.9),
            ("Guarantor 2", "Name", "L. Unsure", "person_name", 0.15),
        ]
    )
    assert len(rows) == 1


def test_a_second_name_beside_the_customers_is_a_co_applicant() -> None:
    rows = _rows(
        [("", "Name", "R. Synthamma & P. Testan", "customer_name", 0.8)],
        [("BORROWERS :", "2.", "P. Testan", "person_name", 0.8)],
    )
    assert _names(rows) == ["P. Testan"]
    assert rows[1]["customer_type"].value == "Coapplicant"
