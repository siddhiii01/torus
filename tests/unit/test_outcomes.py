"""Why a column is empty: every cause has its own code, and no text leaks."""

from __future__ import annotations

import json

import pytest

from torus.config import load_config
from torus.config.schemas import TemplateConfig
from torus.core.models import BBox, PageTypePrediction, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.llm_mapper import REASON_OFF_ROUTE
from torus.mapping.rows import PageOwner
from torus.readers.general_vlm.transcription import parse_answers, parse_transcription
from torus.run_log import RunLog, crash_note
from torus.service import outcomes as oc
from torus.service.readings import SavedPage, SavedReadings, rebuild
from torus.service.run import _second_type

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.4)


@pytest.fixture(scope="module")
def template() -> TemplateConfig:
    return load_config().template("deb_v1")


def _text(label: str, value: str = "") -> TranscribedText:
    return TranscribedText(label=label, value=value, piece=PIECE)


def _saved(*pages: SavedPage) -> SavedReadings:
    return SavedReadings(
        file_stem="scan",
        document_id="doc",
        template_id="deb_v1",
        page_count=len(pages),
        owners=[PageOwner(page_index=p.index, person_index=0) for p in pages],
        pages=list(pages),
    )


def test_empty_answers_are_kept_apart_from_answers() -> None:
    reply = json.dumps(
        {
            "items": [
                {"section": "", "label": "City", "value": "PUNE"},
                {"section": "", "label": "PAN", "value": None},
                {"section": "", "label": "DOB", "value": "DD/MM/YYYY"},
                {"section": "", "label": "", "value": None},
                {"section": "", "label": "Bad", "value": 5},
            ]
        }
    )
    found, empty = parse_answers(reply)
    assert [i.label for i in found] == ["City"]
    assert [i.label for i in empty] == ["PAN", "DOB"]
    assert parse_transcription(reply) == found


def test_each_cause_has_its_own_outcome(template: TemplateConfig) -> None:
    page = SavedPage(
        index=0,
        page_type="application_form",
        texts=[_text("Name of the Applicant", "JANE DOE"), _text("Passprt No", "X")],
        empty=[_text("Gender")],
    )
    found = oc.page_outcomes(page, template)
    assert found["customer_name"] == oc.MATCHED_EXACT
    assert found["passport"] == oc.MATCHED_FUZZY
    assert found["gender"] == oc.ANSWER_EMPTY
    assert found["voter_id"] == oc.NOT_SEEN
    cut = page.model_copy(update={"unread": True})
    assert oc.page_outcomes(cut, template)["voter_id"] == oc.PIECE_FAILED
    blank = SavedPage(index=0, page_type="blank", skipped=True)
    assert set(oc.page_outcomes(blank, template).values()) == {oc.SKIPPED}


def test_text_on_an_unexpected_page_type_is_used_only_to_fill_a_gap(
    template: TemplateConfig,
) -> None:
    other = SavedPage(
        index=0, page_type="other", texts=[_text("Passport No", "K1234567")]
    )
    assert oc.page_outcomes(other, template)["passport"] == oc.MATCHED_OFF_ROUTE
    result = rebuild(_saved(other), template, config_hash="c")
    value = result.rows[0]["passport"]
    assert value.value == "K1234567" and value.status is FieldStatus.NEEDS_REVIEW
    assert REASON_OFF_ROUTE in (value.reason or "")
    assert [t.value for t in result.unmatched] == ["K1234567"]

    form = SavedPage(
        index=1,
        page_type="application_form",
        texts=[_text("Passport No", "K7654321")],
    )
    both = rebuild(_saved(other, form), template, config_hash="c")
    value = both.rows[0]["passport"]
    assert value.value == "K7654321" and "K1234567" in (value.reason or "")

    # A passport number has one fixed form: a reading that fails it is only noted.
    damaged = form.model_copy(update={"texts": [_text("Passport No", "K12")]})
    value = rebuild(_saved(other, damaged), template, config_hash="c").rows[0][
        "passport"
    ]
    assert value.value == "K1234567" and "K12" in (value.reason or "")
    assert value.status is FieldStatus.NEEDS_REVIEW


def test_an_address_on_an_unexpected_page_adds_no_row(template: TemplateConfig) -> None:
    page = SavedPage(index=0, page_type="other", texts=[_text("PIN Code", "411001")])
    result = rebuild(_saved(page), template, config_hash="c")
    assert len(result.rows) == 1
    assert "411001" in [t.value for t in result.unmatched]


def test_second_page_type_is_searched_too(template: TemplateConfig) -> None:
    page = SavedPage(
        index=0,
        page_type="other",
        also_types=["application_form"],
        texts=[_text("Passport No", "K1234567")],
    )
    assert oc.page_outcomes(page, template)["passport"] == oc.MATCHED_EXACT


def test_second_type_only_when_unsure_and_never_blank() -> None:
    config = load_config()
    blank = config.page_types.multi_person.blank_page_type

    def second(confidence: float, *others: str) -> str | None:
        return _second_type(
            PageTypePrediction(
                page_type="other",
                confidence=confidence,
                alternatives=[(name, 0.1) for name in others],
            ),
            config,
        )

    assert second(0.95, "id_card") is None
    assert second(0.4, blank, "id_card") == "id_card"
    assert second(0.4) is None


def test_report_holds_no_document_text(template: TemplateConfig) -> None:
    page = SavedPage(
        index=0,
        page_type="application_form",
        requests=4,
        texts=[_text("Name of the Applicant", "JANE DOE"), _text("Zebra", "QUAGGA")],
        empty=[_text("Unicorn")],
    )
    saved = _saved(page)
    result = rebuild(saved, template, config_hash="c")
    report = oc.stage_report(saved, result, template, settings={"calibrated": False})
    assert report["totals"]["model_requests_for_reading"] == 4
    assert report["totals"]["answers_read"] == 2
    written = json.dumps(report) + "\n".join(oc.page_summary(page, template))
    for text in ("JANE", "Zebra", "QUAGGA", "Unicorn", "Name of the Applicant"):
        assert text not in written


@pytest.mark.parametrize(
    ("url", "scope"),
    [
        ("", "not_configured"),
        ("http://localhost:1", "this_computer"),
        ("http://127.0.0.1:1", "this_computer"),
        ("http://10.0.0.1", "private_network"),
        ("https://models.example.com/v1", "remote_host"),
    ],
)
def test_settings_say_where_the_model_runs_without_naming_it(
    url: str, scope: str
) -> None:
    assert oc.endpoint_scope(url) == scope
    settings = oc.run_settings(
        load_config(), readers=["local_vlm"], remote_url=url, calibrated=False
    )
    assert "example.com" not in json.dumps(settings)


def test_saved_log_hides_the_file_name(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "log.txt"
    with RunLog(path, ["1111222233334444.pdf", "a.pdf"]) as log:
        log("1111222233334444.pdf: STEP 1/7 LOAD")
        log("saved C:/out/1111222233334444_output.xlsx")
    saved = path.read_text(encoding="utf-8")
    assert "1111222233334444" not in saved and "file 1" in saved


def test_crash_note_says_where_but_not_what() -> None:
    try:
        int("SECRET VALUE")
    except ValueError as exc:
        note = crash_note(exc)
    assert "ValueError" in note and "test_outcomes.py" in note
    assert "SECRET" not in note
