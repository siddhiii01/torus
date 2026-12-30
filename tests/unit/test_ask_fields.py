"""Asking the model for a page's fields by description, beside the older reading."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PIL import Image

from torus.cli import _with_ask_fields, main
from torus.config import load_config
from torus.config.schemas import FieldSpec, VisionLocalizationConfig
from torus.core.errors import ReaderError
from torus.core.models import WORKED_OUT_LABEL, BBox, TranscribedText
from torus.core.types import FieldType
from torus.mapping.rows import PageOwner
from torus.readers.general_vlm.ask_fields import (
    ask_schema,
    build_ask_messages,
    parse_ask_answers,
)
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.general_vlm.transcription import (
    build_transcription_messages,
    locate_texts,
    unmatched_texts,
)
from torus.service.outcomes import MATCHED_ASKED, page_outcomes
from torus.service.readings import (
    SavedPage,
    SavedReadings,
    asking_template,
    fields_for_page,
    rebuild,
)

PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
CONFIG = load_config()
DEB = CONFIG.template("deb_v1").model_copy(
    update={"leave_empty": [], "only_written": False, "min_model_confidence": 0.0}
)


def _spec(key: str, **more: Any) -> FieldSpec:
    return FieldSpec(
        key=key,
        excel_header=key.title(),
        description=f"Meaning of {key}.",
        type=FieldType.TEXT,
        **more,
    )


TOWN = _spec("town", synonyms=["Town"])
SECTOR = _spec("sector", may_suggest=["Trading", "Farming"])


def _reply(
    *answers: tuple[str, str, list[str]], suggest: tuple[tuple[str, str], ...] = ()
) -> str:
    return json.dumps(
        {
            "answers": [
                {"section": "", "label": k, "value": v, "fields": f}
                for k, v, f in answers
            ],
            "suggestions": [{"field": f, "value": v} for f, v in suggest],
        }
    )


def _text(field: str | None, label: str, value: str) -> TranscribedText:
    return TranscribedText(label=label, value=value, piece=PIECE, asked_field=field)


def test_prompt_and_schema_hold_the_given_fields_only() -> None:
    system, user = build_ask_messages([TOWN, SECTOR])
    assert "Meaning of town." in user["content"] and "Farming" in user["content"]
    assert "close-ups" not in system["content"]
    assert "close-ups" in build_ask_messages([TOWN], close_ups=True)[0]["content"]
    schema = ask_schema([TOWN, SECTOR])["properties"]
    answer = schema["answers"]["items"]["properties"]
    assert answer["fields"]["items"]["enum"] == ["town", "sector"]
    # The model reads the value before it names a field for it.
    assert list(answer) == ["section", "label", "value", "fields"]
    assert schema["suggestions"]["items"]["properties"]["field"]["enum"] == ["sector"]
    assert "suggestions" not in ask_schema([TOWN])["properties"]


def test_prompt_leaves_out_how_to_choose_between_answers() -> None:
    text = "MEANING: A town.\nHOW TO CHOOSE: The best.\nNOT: A state."
    plain = TOWN.model_copy(update={"description": text})
    sent = build_ask_messages([plain])[1]["content"]
    assert "NOT: A state." in sent and "The best." not in sent
    sent = build_ask_messages([plain.model_copy(update={"may_suggest": ["A"]})])
    assert "The best." in sent[1]["content"]  # it says how to work the answer out


def test_answers_are_kept_once_per_named_field() -> None:
    reply = _reply(
        ("Where do you live", "Springfield", ["town", "sector", "town"]),
        ("Town", "null", ["town"]),
        ("Rent", "4,500", []),
        ("Town", "Shelbyville", ["unlisted"]),
        suggest=(("sector", "Trading"), ("sector", "Mining"), ("town", "Trading")),
    )
    found = parse_ask_answers(reply, [TOWN, SECTOR])
    assert [(i.asked_field, i.label, i.value) for i in found] == [
        ("town", "Where do you live", "Springfield"),
        ("sector", "Where do you live", "Springfield"),
        (None, "Rent", "4,500"),
        (None, "Town", "Shelbyville"),
        ("sector", WORKED_OUT_LABEL, "Trading"),
    ]
    with pytest.raises(ReaderError):
        parse_ask_answers("no json", [TOWN])


@pytest.mark.parametrize(
    ("field", "label", "value", "used"),
    [
        ("address_pincode", "Pin", "600001", True),
        ("address_pincode", "Quantity", "100 -", False),
        ("mobile_no", "", "9000000001", True),
        ("dob", "Born on", "01/02/1980", True),
        ("dob", "Date:", "01/02/1980", False),
        ("sanction_date", "", "01/02/1980", False),
        ("roi", "payable at", "11.25 %", True),
        ("roi", "Loan required", "Rs. 10,000/-", False),
        ("business_type", "Main work", "Main work", False),
        ("nature_of_facility_docs", "Name of the loan", "Loan name :", False),
        ("business_category", WORKED_OUT_LABEL, "Small", True),
        ("business_type", WORKED_OUT_LABEL, "Tailor", False),
    ],
)
def test_a_field_the_model_chose_has_to_pass_the_checks(
    field: str, label: str, value: str, used: bool
) -> None:
    found = locate_texts([_text(field, label, value)], DEB.fields, page_index=0)
    assert (field in {item.field_key for item in found}) is used


def test_an_answer_the_model_left_out_is_still_matched_by_its_label() -> None:
    for asked in (None, "address_pincode"):
        found = locate_texts(
            [_text(asked, "Ration Card No", "ABC123456789012")],
            DEB.fields,
            page_index=0,
        )
        assert [item.field_key for item in found] == ["ration_card"]


def test_the_model_decides_the_field_whatever_the_label_says() -> None:
    asked = _text("town", "Sector", "Springfield")
    fields = [TOWN, _spec("other", synonyms=["Sector"])]
    assert [f.field_key for f in locate_texts([asked], fields, page_index=0)] == [
        "town"
    ]
    assert unmatched_texts([asked], fields, page_index=0) == []
    by_label = _text(None, "Sector", "Springfield")
    assert [f.field_key for f in locate_texts([by_label], fields, page_index=0)] == [
        "other"
    ]


@pytest.mark.parametrize("mode", ["ask", "transcribe"])
def test_reader_sends_the_fields_only_in_ask_mode(mode: str) -> None:
    sent: list[str] = []

    class Client:
        def complete_structured(self, messages: Any, **_: Any) -> object:
            sent.append(messages[1]["content"])
            text = (
                _reply(("Lives at", "Springfield", ["town"]))
                if mode == "ask"
                else '{"items": []}'
            )
            return SimpleNamespace(text=text, done_reason="stop")

    batch = LocalVlmReader(client=cast(Any, Client())).transcribe_page_fields(
        Image.new("RGB", (300, 400), "white"),
        [TOWN],
        VisionLocalizationConfig(mode=cast(Any, mode), tile_rows=1, tile_cols=1),
        page_index=0,
    )
    assert ("Meaning of town." in sent[0]) is (mode == "ask")
    assert [f.value for f in batch.fields] == (["Springfield"] * (mode == "ask"))


def _saved(asked: bool, page_type: str, *texts: TranscribedText) -> SavedReadings:
    return SavedReadings(
        file_stem="synthetic",
        document_id="d",
        template_id="deb_v1",
        page_count=1,
        owners=[PageOwner(page_index=0)],
        pages=[SavedPage(index=0, page_type=page_type, texts=list(texts))],
        asked=asked,
    )


def test_saved_answers_rebuild_and_extra_page_types_count_only_when_asked() -> None:
    answer = _text("mobile_no", "Airtel number", "9000000001")
    row = rebuild(_saved(True, "bank_statement", answer), DEB, config_hash="x").rows[0]
    assert row["mobile_no"].value == "9000000001"
    keys = {f.key for f in fields_for_page(DEB, "bank_statement")}
    more = {f.key for f in fields_for_page(asking_template(DEB), "bank_statement")}
    assert "mobile_no" in more and more != keys
    page = SavedPage(index=0, page_type="bank_statement", texts=[answer])
    outcome = page_outcomes(page, asking_template(DEB))["mobile_no"]
    assert outcome == MATCHED_ASKED


def test_a_written_answer_beats_a_worked_out_one() -> None:
    saved = _saved(
        True,
        "application_form",
        _text("business_category", WORKED_OUT_LABEL, "Small"),
        _text("business_category", WORKED_OUT_LABEL, "Small"),
        _text("business_category", "Main Business", "Retail"),
    )
    cell = rebuild(saved, DEB, config_hash="x", by_rule=True).rows[0][
        "business_category"
    ]
    assert cell.value == "Retail" and cell.status.value == "needs_review"


def test_trial_changes_only_the_reading_and_gets_its_own_hash() -> None:
    trial = _with_ask_fields(CONFIG)
    vision = trial.pipeline.layout.vision_localization
    assert (vision.mode, vision.second_reader, vision.second_look) == (
        "ask",
        None,
        False,
    )
    assert trial.config_hash != CONFIG.config_hash
    assert CONFIG.pipeline.layout.vision_localization.mode == "transcribe"


def test_trial_refuses_a_second_look(tmp_path: Path) -> None:
    source = tmp_path / "page.png"
    Image.new("RGB", (40, 40), "white").save(source)
    command = ["run", str(source), "--template", "deb_v1", "--out", str(tmp_path)]
    assert main([*command, "--ask-fields", "--second-look"]) == 2


def _sure(
    field: str, label: str, value: str, score: float = 1.0, section: str = ""
) -> TranscribedText:
    text = _text(field, label, value)
    return text.model_copy(update={"model_confidence": score, "section": section})


def _rows(asked: bool, *pages: tuple[str, list[TranscribedText]]) -> list[Any]:
    saved = _saved(asked, "application_form").model_copy(
        update={
            "page_count": len(pages),
            "owners": [PageOwner(page_index=i) for i in range(len(pages))],
            "pages": [
                SavedPage(index=i, page_type=kind, texts=texts)
                for i, (kind, texts) in enumerate(pages)
            ],
        }
    )
    return list(rebuild(saved, DEB, config_hash="x", by_rule=True).rows)


def test_best_supported_answer_wins_only_when_fields_were_asked_for() -> None:
    texts = [
        _sure("person_name", "Name of the Applicant", "ASHA RAO"),
        _sure("person_name", "", "ASHA RAU"),
        _sure("person_name", "Name of the Applicant", "ASXA RAQ", 0.1),
        _sure("person_name", "Seen by", "ASHA RAU"),
    ]
    assert (
        _rows(True, ("application_form", texts))[0]["person_name"].value == "ASHA RAO"
    )


def test_unusable_answers_leave_not_found_when_fields_were_asked_for() -> None:
    key = "nature_of_facility_docs"  # the sheet says "Not found" when it is empty
    page = ("application_form", [_sure(key, "Type of Loan", "Applicant")])
    asked = _rows(True, page)[0][key]
    assert asked.value is None and asked.status.value == "not_found"
    assert _rows(False, page)[0][key].status.value == "needs_review"


def test_a_landmark_does_not_replace_a_badly_read_street() -> None:
    texts = [
        _sure("address_line2", "Address 2", "LAKE VIEW", 0.1),
        _sure("address_line2", "Landmark", "NEAR THE BANK"),
    ]
    row = _rows(True, ("application_form", texts))[0]
    assert row["address_line2"].value == "LAKE VIEW"


@pytest.mark.parametrize(
    ("asked", "house", "score", "rows"),
    [
        (True, "7-3", 1.0, 2),
        (True, "7-3", 0.6, 1),  # may be the same number, misread
        (True, "4-2", 1.0, 1),
        (False, "7-3", 1.0, 1),
    ],
)
def test_another_house_in_the_same_street_gets_a_row(
    asked: bool, house: str, score: float, rows: int
) -> None:
    form = [
        _sure("address_line1", "Address 1", "4/2", section="Residence"),
        _sure("address_line2", "Address 2", "LAKE VIEW STREET", section="Residence"),
        _sure("address_pincode", "PIN Code", "600001", section="Residence"),
    ]
    card = [
        _sure("address_line1", "Address 1", house, score),
        _sure("address_line2", "Address 2", "LAKE VIEW STREET"),
        _sure("address_pincode", "PIN Code", "600001"),
    ]
    found = _rows(asked, ("application_form", form), ("id_card", card))
    assert len(found) == rows


def test_an_address_that_was_not_split_fills_only_the_pin_code() -> None:
    whole = "4/2 LAKE VIEW STREET SPRINGFIELD 600001"
    keys = ("address_line1", "address_line2", "address_city", "address_pincode")
    texts = [_sure(key, "Lives at", whole) for key in keys]
    found = locate_texts(texts, DEB.fields, page_index=0)
    assert [(i.field_key, i.value) for i in found] == [("address_pincode", "600001")]


def test_mode_mark_is_not_part_of_the_settings_fingerprint() -> None:
    assert "asked" not in DEB.model_dump()
    assert asking_template(DEB).asked and not DEB.asked


def test_both_prompts_ask_for_every_address_and_its_landmark() -> None:
    asked = build_ask_messages(DEB.scored_fields())[0]["content"]
    copied = build_transcription_messages()[0]["content"]
    for prompt in (asked, copied):
        assert "Landmark" in prompt and "parents' home and the office" in prompt
    assert "word by word" in asked
