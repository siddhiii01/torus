"""Values of another person or place stay out of the main cell but are listed."""

from __future__ import annotations

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, FieldValue
from torus.core.types import FieldStatus
from torus.mapping.llm_mapper import LlmFieldMapper
from torus.mapping.rows import FieldObservation, PlannedRow, RowPlan


def _map(
    key: str, *found: tuple[str, str, str], template: TemplateConfig | None = None
) -> FieldValue:
    values = [
        FieldObservation(
            column_key=key,
            region_id=f"r{index}",
            page_index=0,
            bbox=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
            section_id=section,
            pdf_label=label,
            text=text,
            confidence=0.5,
            anchored=True,
        )
        for index, (section, label, text) in enumerate(found)
    ]
    row = PlannedRow(
        person_index=None, person_role=None, address_group=None, values={key: values}
    )
    template = template or load_config().template("deb_v1").model_copy(
        update={"only_written": False, "min_model_confidence": 0.0}
    )
    return LlmFieldMapper(None).map_plan(RowPlan(rows=[row]), template)[0][key]


def test_applicant_value_wins_and_the_spouse_is_only_noted() -> None:
    value = _map(
        "customer_name",
        ("add_on_card_option", "Name as desired on the card", "MARY ROE"),
        ("advantage_options", "Name as desired on the card", "JOHN DOE"),
    )
    assert value.value == "JOHN DOE"
    assert "MARY ROE" in (value.reason or "")


def test_two_answers_give_one_cell_and_a_note_with_both() -> None:
    value = _map("gender", ("unknown", "Gender", "F"), ("unknown", "Gender", "M"))
    assert value.value == "Female"
    assert value.status is FieldStatus.NEEDS_REVIEW
    assert "Gender: F" in (value.reason or "") and "Gender: M" in (value.reason or "")


def test_value_found_only_in_another_section_is_kept_with_a_warning() -> None:
    value = _map("mobile_no", ("office", "Mobile", "9876543210"))
    assert value.value == "9876543210"
    assert "ONLY IN SECTION office" in (value.reason or "")


def test_landmark_is_used_only_without_a_better_address_line() -> None:
    landmark = ("current_residence", "Landmark", "NEAR PARK")
    value = _map(
        "address_line3", landmark, ("current_residence", "Address 3:", "OLD TOWN")
    )
    assert value.value == "OLD TOWN" and "NEAR PARK" in (value.reason or "")
    assert _map("address_line3", landmark).value == "NEAR PARK"
    line2 = _map(
        "address_line2",
        ("current_residence", "Locality", "OLD TOWN"),
        ("current_residence", "Street Name", "MAIN ROAD"),
    )
    assert line2.value == "MAIN ROAD"


def test_na_is_never_an_answer_but_stays_in_the_note() -> None:
    alone = _map("email_id", ("unknown", "e-mail", "-NA-"))
    assert alone.value is None and "-NA-" in (alone.reason or "")
    value = _map(
        "email_id", ("unknown", "e-mail", "-NA-"), ("unknown", "e-mail", "a@b.in")
    )
    assert value.value == "a@b.in" and "-NA-" in (value.reason or "")


def test_answer_read_most_often_wins_and_a_tie_is_reviewed() -> None:
    label = "PIN Code"
    value = _map(
        "address_pincode",
        ("a", label, "700 006"),
        ("b", label, "700101"),
        ("c", label, "700006"),
        ("d", label, "700006"),
    )
    assert value.value == "700006"
    assert "READ THE SAME 3 TIMES" in (value.reason or "")
    assert "700101" in (value.reason or "")
    tie = _map("address_pincode", ("a", label, "700006"), ("b", label, "700101"))
    assert tie.value == "700006" and "700101" in (tie.reason or "")
    assert tie.status is FieldStatus.NEEDS_REVIEW


def test_name_fragments_do_not_join_the_full_name() -> None:
    value = _map(
        "customer_name",
        ("options", "Name as desired on the card", "JOHN DOE"),
        ("unknown", "Middle Name", "WAR"),
        ("unknown", "Last Name", "OE"),
    )
    assert value.value == "JOHN DOE" and "WAR" in (value.reason or "")


def test_every_application_form_field_also_reads_continuation_pages() -> None:
    for field in load_config().template("deb_v1").scored_fields():
        if "application_form" in field.look_in:
            assert "form_continuation" in field.look_in, field.key
