"""General rules for choosing answers, rows and empty pages (synthetic values)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from torus.config import load_config
from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import BBox, FieldValue, ValidationResult
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.answers import fits_field, is_unticked_choice
from torus.mapping.derived import fill_derived
from torus.mapping.llm_mapper import LlmFieldMapper
from torus.mapping.rows import (
    FieldObservation,
    PageOwner,
    group_address_blocks,
    plan_rows,
)
from torus.preprocess import looks_empty

BOX = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    template = load_config().template("deb_v1")
    # The choice between answers; test_only_written.py has the strict setting.
    return template.model_copy(
        update={"only_written": False, "min_model_confidence": 0.0}
    )


_seq = iter(range(10_000))


def _obs(
    key: str,
    text: str,
    *,
    label: str = "Label",
    section: str = "unknown",
    page: int = 0,
    passed: bool | None = None,
    doubtful: bool = False,
) -> FieldObservation:
    checks = (
        []
        if passed is None
        else [ValidationResult(validator_name="check", passed=passed)]
    )
    return FieldObservation(
        column_key=key,
        region_id=f"r{next(_seq)}",
        page_index=page,
        bbox=BOX,
        pdf_label=label,
        section_id=section,
        text=text,
        confidence=0.0,
        anchored=True,
        validator_results=checks,
        doubtful_page=doubtful,
    )


def _rows(template: TemplateConfig, *found: FieldObservation) -> list[Row]:
    owners = [
        PageOwner(page_index=p) for p in sorted({0, *(o.page_index for o in found)})
    ]
    grouped = group_address_blocks(owners, found, template)
    return LlmFieldMapper(None).map_plan(plan_rows(owners, grouped, template), template)


def _one(template: TemplateConfig, *found: FieldObservation) -> FieldValue:
    return _rows(template, *found)[0][found[0].column_key]


# --- choosing between readings ----------------------------------------------


def test_junk_read_twice_does_not_beat_one_sound_phone(template) -> None:
    value = _one(
        template,
        _obs("landline_no", "[1] [0]"),
        _obs("landline_no", "[1] [0]", section="other_part"),
        _obs("landline_no", "2345678"),
    )
    assert value.value == "2345678"
    assert "[1] [0]" in (value.reason or "")


def test_value_that_passes_its_check_beats_repeated_failures(template) -> None:
    value = _one(
        template,
        _obs("address_pincode", "1100", passed=False),
        _obs("address_pincode", "1100", passed=False, section="b"),
        _obs("address_pincode", "110001", passed=True),
    )
    assert value.value == "110001"


def test_only_reading_is_kept_even_when_its_check_fails(template) -> None:
    """Older ID formats fail the check although they are read correctly."""
    value = _one(template, _obs("dl_no", "ZZ-01 2003 12345", passed=False))
    assert value.value == "ZZ-01 2003 12345"
    assert value.status is FieldStatus.NEEDS_REVIEW


def test_written_words_stay_visible_when_nothing_better_exists(template) -> None:
    assert _one(template, _obs("pan", "APPLIED FOR", passed=False)).value == (
        "APPLIED FOR"
    )


def test_more_complete_date_is_shown_and_both_are_noted(template) -> None:
    value = _one(template, _obs("dob", "1 0 1980"), _obs("dob", "01/02/1980"))
    assert value.value == "01/02/1980" and "1 0 1980" in (value.reason or "")
    assert value.status is FieldStatus.NEEDS_REVIEW


@pytest.mark.parametrize("text", ["YES / NO", "yes/no", "Y | N", "NO / YES"])
def test_unticked_options_are_not_an_answer(template, text: str) -> None:
    assert is_unticked_choice(text)
    value = _one(template, _obs("passport", text))
    assert value.value is None
    assert value.status is FieldStatus.NEEDS_REVIEW  # read, so not "not found"
    assert text in (value.reason or "")


@pytest.mark.parametrize("text", ["Yes", "N/A", "12/14 MAIN ROAD", "NO / 12", "NO:1/2"])
def test_real_answers_are_not_mistaken_for_options(text: str) -> None:
    assert not is_unticked_choice(text)


def test_table_wording_repeated_beside_many_labels_is_not_an_answer(template) -> None:
    row = _rows(
        template,
        _obs("customer_name", "Sheet", label="Name", page=1),
        _obs("dob", "Sheet", label="Birth date", page=1),
        _obs("address_city", "Sheet", label="City", page=1),
        _obs("customer_name", "JANE DOE", label="Name"),
    )[0]
    assert row["customer_name"].value == "JANE DOE"
    assert row["dob"].value is None and row["address_city"].value is None
    assert "Sheet" in (row["dob"].reason or "")


def test_name_that_repeats_honestly_is_kept(template) -> None:
    row = _rows(
        template,
        _obs("customer_name", "DELHI", label="Name"),
        _obs("address_city", "DELHI", label="City"),
        _obs("address_state", "DELHI", label="State"),
    )[0]
    assert row["customer_name"].value == "DELHI"
    # Two labels only: one misplaced date must not cost the person their name.
    row = _rows(
        template,
        _obs("customer_name", "JANE DOE", label="Name"),
        _obs("dob", "JANE DOE", label="Birth date"),
    )[0]
    assert row["customer_name"].value == "JANE DOE"


def test_values_from_a_doubtful_page_are_only_noted(template) -> None:
    value = _one(
        template,
        _obs("dob", "01/01/1990", page=1, doubtful=True),
        _obs("dob", "02/03/1980"),
    )
    assert value.value == "02/03/1980" and "01/01/1990" in (value.reason or "")
    alone = _one(template, _obs("dob", "01/01/1990", page=1, doubtful=True))
    assert alone.value is None and "01/01/1990" in (alone.reason or "")
    assert alone.status is FieldStatus.NEEDS_REVIEW


def test_shape_check_is_loose(template) -> None:
    def fits(key: str, text: str) -> bool:
        spec = template.field(key)
        assert isinstance(spec, FieldSpec)
        return fits_field(spec, text)

    assert fits("dob", "16 Mar 71") and not fits("dob", "Application")
    assert fits("voter_id", "ZZ/01/002/0003456") and not fits("voter_id", "Yes")
    assert fits("customer_name", "O'NEIL") and fits("address_line1", "12")


# --- address rows -----------------------------------------------------------

HOME = [
    ("address_line1", "1 LAKE ROAD", "Address 1"),
    ("address_city", "PUNE", "City"),
]


def _home() -> list[FieldObservation]:
    return [_obs(k, t, label=lb, section="current_residence") for k, t, lb in HOME]


def test_clear_office_block_gets_its_own_row(template) -> None:
    rows = _rows(
        template,
        # Read first on the page: the home address must still be the first row.
        _obs("address_line1", "9 MILL LANE", label="Address 1", section="office"),
        _obs("address_line3", "DOCKS", label="Address 3", section="office"),
        *_home(),
        _obs("customer_name", "JANE DOE"),
        _obs("dob", "02/03/1980"),
    )
    assert [r["address_line1"].value for r in rows] == ["1", "9"]
    assert rows[1]["address_line3"].value == "DOCKS"
    assert "ONLY IN SECTION" not in (rows[1]["address_line1"].reason or "")
    assert [r["customer_name"].value for r in rows] == ["JANE DOE", "JANE DOE"]
    assert rows[1]["dob"].value is None


def test_extra_row_repeats_the_decision_made_on_the_main_row(template) -> None:
    rows = _rows(
        template,
        *_home(),
        _obs("address_line1", "9 MILL LANE", label="Address 1", section="office"),
        _obs("address_line3", "DOCKS", label="Address 3", section="office"),
        _obs("customer_name", "JANE DOE", label="Name"),
        _obs("customer_name", "Sheet", label="Name", page=1),
        _obs("dob", "Sheet", label="Birth date", page=1),
        _obs("address_city", "Sheet", label="City", page=1),
        _obs("gender", "F", label="Gender"),
        _obs("gender", "M", label="Gender", section="spouse"),
    )
    assert len(rows) == 2
    for key in template.repeat_on_address_rows:
        assert rows[1][key] == rows[0][key]
    assert rows[1]["customer_name"].value == "JANE DOE"
    assert rows[1]["gender"].value == "Female"


def test_unclear_office_block_stays_on_one_row(template) -> None:
    one_label = _obs("address_line1", "9 MILL LANE", label="Office", section="office")
    rows = _rows(template, *_home(), one_label)
    assert len(rows) == 1 and rows[0]["address_line1"].value == "1"


def test_only_address_is_never_moved_off_the_main_row(template) -> None:
    rows = _rows(
        template,
        _obs("address_line1", "9 MILL LANE", label="Address 1", section="office"),
        _obs("address_line3", "DOCKS", label="Address 3", section="office"),
    )
    assert len(rows) == 1 and rows[0]["address_line1"].value == "9"


# --- derived columns --------------------------------------------------------


def test_page_count_and_page_of_a_value(template) -> None:
    rows = _rows(template, _obs("roi", "12.5%", page=6))
    row = fill_derived(rows, template, page_count=9)[0]
    assert row["page_count"].value == "9"
    assert row["page_no_of_roi"].value == "7"
    unknown = fill_derived(rows, template, page_count=None)[0]
    assert unknown["page_count"].value is None


def test_no_page_number_without_the_value(template) -> None:
    row = fill_derived(_rows(template, _obs("dob", "1/1/1980")), template, page_count=1)
    assert row[0]["page_no_of_roi"].value is None


# --- empty pages ------------------------------------------------------------


def _paper() -> Image.Image:
    return Image.new("L", (1240, 1754), 250)


def test_specks_and_dark_edges_look_empty() -> None:
    image = _paper()
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(3)
    for x, y in rng.integers((100, 120), (1140, 1630), size=(12, 2)):
        draw.ellipse((x, y, x + 8, y + 8), fill=0)
    draw.rectangle((0, 0, 40, 1754), fill=0)  # scanner border
    assert looks_empty(image)


@pytest.mark.parametrize("shade", [0, 150])
def test_one_short_line_is_not_empty(shade: int) -> None:
    image = _paper()
    draw = ImageDraw.Draw(image)
    for i in range(6):  # six letter-sized strokes side by side
        draw.rectangle((400 + 22 * i, 800, 412 + 22 * i, 822), outline=shade, width=3)
    assert not looks_empty(image)


# --- Excel ------------------------------------------------------------------


def test_not_found_text_only_where_configured_and_once_per_file(
    template, tmp_path
) -> None:
    from openpyxl import load_workbook

    from torus.core.models import ExtractionResult
    from torus.output.excel import write_blank_template, write_workbook

    rows = _rows(
        template,
        *_home(),
        _obs("address_line1", "9 MILL LANE", label="Address 1", section="office"),
        _obs("address_line3", "DOCKS", label="Address 3", section="office"),
    )
    result = ExtractionResult(
        document_id="d", template_id=template.id, rows=rows, config_hash="c"
    )
    blank = write_blank_template(template, tmp_path / "t.xlsx")
    write_workbook(blank, tmp_path / "o.xlsx", template, [result])
    sheet = load_workbook(tmp_path / "o.xlsx").worksheets[0]
    roi, cin = template.field("roi").excel_col, template.field("cin").excel_col
    assert sheet.cell(2, roi).value == "Not found"
    assert sheet.cell(3, roi).value is None
    assert sheet.cell(2, cin).value is None
