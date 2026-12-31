"""The second look when the model named the field of each answer (--ask-fields)."""

from __future__ import annotations

from typing import Any

from PIL import Image

from torus.cli import _with_ask_fields, _with_second_look
from torus.config import load_config
from torus.core.models import (
    WORKED_OUT_LABEL,
    BBox,
    Evidence,
    FieldValue,
    TranscribedText,
)
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner, PlannedRow
from torus.readers.general_vlm.ask_fields import build_ask_messages
from torus.readers.general_vlm.second_look import (
    NOT_VISIBLE,
    READ,
    UNCLEAR,
    Question,
    SecondAnswer,
    build_second_look_messages,
)
from torus.service.readings import (
    NOTE_FIRST_KEPT,
    SavedPage,
    SavedReadings,
    _mapped,
    _nothing_lost,
    asking_template,
    observe_saved,
    readable_fields,
    rebuild,
)
from torus.service.second_look import find_doubts, look_twice, make_question

DEB = load_config().template("deb_v1")
STRIP = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.3)
LABEL_AT = BBox(x0=0.05, y0=0.10, x1=0.12, y1=0.115)


def _text(
    key: str | None, value: str, sure: float, *, label: str = "Cell", section: str = ""
) -> TranscribedText:
    return TranscribedText(
        section=section,
        label=label,
        value=value,
        piece=STRIP,
        asked_field=key,
        model_confidence=sure,
    )


def _look(
    *texts: TranscribedText, answer: SecondAnswer, **more: Any
) -> tuple[SavedPage, list[Question]]:
    page = SavedPage(index=0, page_type="application_form", texts=list(texts), **more)
    asked: list[Question] = []

    def ask(index: int, questions: Any) -> list[SecondAnswer]:
        asked.extend(questions)
        return [answer for _ in questions]

    changed = look_twice(
        {0: page},
        {0: Image.new("RGB", (1000, 1400), "white")},
        asking_template(DEB),
        ask,
        below=0.9,
        only_unsure=True,
        find_words=lambda image: [("Cell", LABEL_AT)],
    )
    return changed.get(0, page), asked


# As before keep_doubtful_from: a doubtful value leaves the cell empty.
STRICT = DEB.model_copy(update={"keep_doubtful_from": None})


def _cell(page: SavedPage, key: str, template: Any = DEB) -> Any:
    saved = SavedReadings(
        file_stem="synthetic",
        document_id="d",
        template_id=DEB.id,
        page_count=1,
        owners=[PageOwner(page_index=0)],
        pages=[page],
        asked=True,
    )
    return rebuild(saved, template, config_hash="x", by_rule=True).rows[0][key].value


def test_only_unsure_answers_for_a_column_are_read_again() -> None:
    nothing = SecondAnswer(NOT_VISIBLE)
    kept = [
        _text("mobile_no", "9000000001", 0.95),
        _text(None, "a stray note", 0.2, label="Remarks"),
        _text("gender", "Male", 0.2, label=WORKED_OUT_LABEL),
        _text(
            "business_category", "Retail", 0.2, label="Business"
        ),  # left empty anyway
    ]
    empty = [_text(None, "", 0.2, label="Email")]
    assert _look(*kept, answer=nothing, empty=empty)[1] == []
    assert len(_look(_text("mobile_no", "9000000001", 0.89), answer=nothing)[1]) == 1


def test_a_value_read_surely_elsewhere_is_not_asked_again() -> None:
    texts = [
        _text("mobile_no", "9000000001", 0.6),
        _text("mobile_no", "90000 00001", 0.95, label="Phone"),
    ]
    assert _look(*texts, answer=SecondAnswer(NOT_VISIBLE))[1] == []


def test_a_corrected_value_keeps_its_field_whatever_the_label_says() -> None:
    first = _text("mobile_no", "900000007", 0.6)
    page, asked = _look(first, answer=SecondAnswer(READ, "9000000007", 0.97))
    assert len(asked) == 1 and asked[0].located
    assert page.texts[-1].asked_field == "mobile_no"
    assert _cell(page, "mobile_no") == "9000000007"


def test_the_same_second_reading_makes_a_guess_usable() -> None:
    first = _text("mobile_no", "9000000001", 0.4)
    alone = SavedPage(index=0, page_type="application_form", texts=[first])
    assert _cell(alone, "mobile_no", STRICT) is None
    page, _ = _look(first, answer=SecondAnswer(READ, "9000000001", 0.96))
    assert _cell(page, "mobile_no") == "9000000001"


def test_one_answer_for_two_fields_is_asked_once_and_corrected_in_both() -> None:
    texts = [
        _text(key, "ASHA RAQ", 0.6, label="Name")
        for key in ("customer_name", "person_name")
    ]
    page, asked = _look(*texts, answer=SecondAnswer(READ, "ASHA RAO", 0.97))
    assert len(asked) == 1
    assert [(t.asked_field, t.value) for t in page.texts[2:]] == [
        ("customer_name", "ASHA RAO"),
        ("person_name", "ASHA RAO"),
    ]


def test_an_address_line_is_not_replaced_by_the_whole_address() -> None:
    first = _text("address_line1", "101", 0.4, label="Cell", section="Residence")
    whole = SecondAnswer(READ, "10 HILL ROAD, MODEL TOWN", 0.99)
    page, asked = _look(first, answer=whole)
    assert [t.value for t in page.texts] == ["101"] and len(page.set_aside) == 1
    prompt = str(build_second_look_messages(asked[0]))
    assert "House, flat, door or plot number" in prompt and "101" not in prompt
    # Nothing shows which of two house numbers is right: the first one stays.
    page, _ = _look(first, answer=SecondAnswer(READ, "10", 0.97))
    assert _cell(page, "address_line1") != "10" and len(page.set_aside) == 1


def test_two_lines_under_one_label_are_two_questions() -> None:
    lines = [
        _text("address_line1", "12", 0.5, label="Address"),
        _text("address_line2", "HILL ROAD", 0.5, label="Address"),
    ]
    assert len(_look(*lines, answer=SecondAnswer(NOT_VISIBLE))[1]) == 2


def _states(page: SavedPage) -> list[str | None]:
    return [text.second_look for text in page.texts]


def test_a_value_seen_twice_is_kept_even_when_both_looks_are_unsure() -> None:
    first = _text("mobile_no", "9000000001", 0.4)
    for answer in (
        SecondAnswer(READ, "9000000001", 0.45),
        SecondAnswer(UNCLEAR, "90000000?1"),
        SecondAnswer(READ, "8123456789", 0.99),  # another row
    ):
        page, _ = _look(first, answer=answer)
        assert _cell(page, "mobile_no") == "9000000001"


def test_a_guess_that_the_closer_look_does_not_find_is_not_written() -> None:
    page, _ = _look(
        _text("mobile_no", "9000000001", 0.4), answer=SecondAnswer(NOT_VISIBLE)
    )
    assert _states(page) == ["not_found"] and _cell(page, "mobile_no") is None
    # One that was already good enough stays: a second look never empties a cell.
    page, _ = _look(
        _text("mobile_no", "9000000001", 0.7), answer=SecondAnswer(NOT_VISIBLE)
    )
    assert _cell(page, "mobile_no") == "9000000001"


def test_nothing_unlike_the_first_reading_is_taken_over() -> None:
    first = _text("mobile_no", "9000000001", 0.45)
    page, asked = _look(first, answer=SecondAnswer(READ, "8123456789", 0.99))
    assert asked[0].located
    assert [t.value for t in page.texts] == ["9000000001"]
    assert [t.value for t in page.set_aside] == ["8123456789"]


def test_the_first_value_returns_where_the_corrected_one_empties_the_cell() -> None:
    plan = [PlannedRow(person_index=None, person_role=None, address_group=None)]

    def row(value: str | None) -> dict[str, FieldValue]:
        seen = [Evidence(page_index=0, region_id="r", bbox=STRIP)] if value else []
        return {
            "roi": FieldValue(
                column_key="roi",
                value=value,
                status=FieldStatus.NEEDS_REVIEW,
                confidence=0.0,
                evidence=seen,
            )
        }

    kept = _nothing_lost([row(None)], plan, [row("9%")], plan, DEB)[0]["roi"]
    assert kept.value == "9%" and kept.reason == NOTE_FIRST_KEPT
    better = _nothing_lost([row("8%")], plan, [row("9%")], plan, DEB)[0]["roi"]
    assert better.value == "8%"


def test_a_guessed_further_mobile_is_not_written() -> None:
    texts = [
        _text("mobile_no", "9000000001", 0.99),
        _text("mobile_no", "8123456789", 0.03, label="Phone"),
    ]
    page = SavedPage(index=0, page_type="application_form", texts=texts)
    assert _cell(page, "mobile_no_1") is None and _cell(page, "mobile_no_2") is None


def test_the_first_picture_is_the_whole_strip_with_its_heading() -> None:
    first = _text("mobile_no", "9000000001", 0.6)
    _, asked = _look(first, answer=SecondAnswer(NOT_VISIBLE))
    assert asked[0].band == STRIP and len(asked[0].close) == 2


def test_a_word_inside_a_longer_phrase_is_not_the_label() -> None:
    doubt = next(
        iter(
            find_doubts(
                [
                    SavedPage(
                        index=0,
                        page_type="application_form",
                        texts=[_text("mobile_no", "9000000001", 0.6)],
                    )
                ],
                asking_template(DEB),
                below=0.9,
                only_unsure=True,
            ).values()
        )
    )[0]
    before = BBox(x0=0.0, y0=0.10, x1=0.045, y1=0.115)
    words = [("current", before), ("Cell", LABEL_AT)]
    assert not make_question(doubt, words, {0: LABEL_AT}).located
    assert make_question(doubt, words[1:], {0: LABEL_AT}).located


def test_a_number_split_into_label_and_value_is_put_together() -> None:
    text = _text(None, "20110012345", 0.99, label="KA05")
    page = SavedPage(index=0, page_type="id_card", texts=[text])
    assert _cell(page, "dl_no") == "KA05 20110012345"
    other = text.model_copy(update={"label": "Ref"})
    page = SavedPage(index=0, page_type="id_card", texts=[other])
    assert _cell(page, "dl_no") is None


def test_printed_characters_beside_a_number_are_left_out() -> None:
    texts = [
        _text("mobile_no", "919000000001", 0.99),
        _text("savings_account_no", "N001234567890", 0.99, label="Savings Account No"),
        _text(None, "001234567890/99", 0.9, label="A/c"),
    ]
    page = SavedPage(index=0, page_type="application_form", texts=texts)
    assert _cell(page, "mobile_no") == "9000000001"
    assert _cell(page, "savings_account_no") == "001234567890"


def test_a_permanent_address_in_one_text_gets_its_lines_and_its_phone() -> None:
    home, other = "Present Address", "Permanent Address"
    whole = "FLAT NO.12, LAKE ROAD, HILL COLONY"
    texts = [
        _text("address_line1", "45", 0.95, label="House", section=home),
        _text("address_line2", "MARKET STREET", 0.95, label="Street", section=home),
        _text("address_city", "PUNE", 0.95, label="City", section=home),
        _text("mobile_no", "9000000001", 0.95, label="Mobile", section=home),
        *(
            _text(f"address_line{n}", whole, 0.95, label="Address", section=other)
            for n in (1, 2, 3)
        ),
        _text("address_city", "NASHIK", 0.95, label="City", section=other),
        _text("address_pincode", "422001", 0.95, label="PIN Code", section=other),
        _text("mobile_no", "8123456789", 0.95, label="Mobile", section=other),
    ]
    saved = SavedReadings(
        file_stem="synthetic",
        document_id="d",
        template_id=DEB.id,
        page_count=1,
        owners=[PageOwner(page_index=0)],
        pages=[SavedPage(index=0, page_type="application_form", texts=texts)],
        asked=True,
    )
    rows = rebuild(saved, DEB, config_hash="x", by_rule=True).rows
    keys = ("address_line1", "address_line2", "address_line3", "mobile_no")
    assert [rows[1][key].value for key in keys] == [
        "FLAT NO.12",
        "LAKE ROAD",
        "HILL COLONY",
        "8123456789",
    ]
    assert rows[0]["mobile_no"].value == "9000000001"


# --- a second reading needs something besides itself to replace the first ----


def test_a_different_number_replaces_the_first_only_when_read_elsewhere() -> None:
    first = _text("mobile_no", "9000000007", 0.6)
    answer = SecondAnswer(READ, "9000000001", 1.0)
    page, _ = _look(first, answer=answer)
    assert _cell(page, "mobile_no") == "9000000007"
    assert [t.value for t in page.set_aside] == ["9000000001"]
    note = _text(None, "(m) 90000 00001.", 0.9, label="Office Phone")
    page, _ = _look(first, note, answer=answer)
    assert _cell(page, "mobile_no") == "9000000001"


def test_a_number_that_fails_its_check_is_asked_and_can_be_replaced() -> None:
    first = _text("mobile_no", "900000000", 0.99)
    page, asked = _look(first, answer=SecondAnswer(READ, "9000000001", 0.99))
    assert len(asked) == 1 and _cell(page, "mobile_no") == "9000000001"


def test_two_sure_readings_that_differ_slightly_are_asked_again() -> None:
    texts = [
        _text("mobile_no", "9000000001", 0.99),
        _text("mobile_no", "9000000007", 0.99, label="Phone"),
    ]
    assert len(_look(*texts, answer=SecondAnswer(NOT_VISIBLE))[1]) == 2


def test_a_house_number_is_not_changed_by_a_second_look_alone() -> None:
    first = _text("address_line2", "12/3 HILL ROAD", 0.6)
    page, _ = _look(first, answer=SecondAnswer(READ, "12/31 HILL ROAD", 0.99))
    assert [t.value for t in page.texts] == ["12/3 HILL ROAD"]
    page, _ = _look(first, answer=SecondAnswer(READ, "12/3 HALL ROAD", 0.99))
    assert page.texts[-1].value == "12/3 HALL ROAD"


def test_names_are_not_asked_when_one_is_read_surely() -> None:
    texts = [
        _text("person_name", "ASHA RAO", 0.98, label="Name"),
        _text("person_name", "R Kumar", 0.3, label="Officer"),
    ]
    assert _look(*texts, answer=SecondAnswer(NOT_VISIBLE))[1] == []


def test_a_printed_choice_read_twice_is_not_more_certain() -> None:
    first = _text("nature_of_facility_docs", "Home / Car Loan", 0.3, label="Loan type")
    page, _ = _look(first, answer=SecondAnswer(READ, "Home / Car Loan", 1.0))
    assert page.texts[0].model_confidence == 0.3
    assert _cell(page, "nature_of_facility_docs") is None


# --- placing ----------------------------------------------------------------


def _page_of(*texts: TranscribedText) -> SavedPage:
    return SavedPage(index=0, page_type="application_form", texts=list(texts))


def test_two_spellings_of_one_choice_do_not_conflict() -> None:
    page = _page_of(
        _text("gender", "Male", 0.99, label="Sex"),
        _text("gender", "M", 0.99, label="Gender"),
    )
    assert _cell(page, "gender") == "Male"
    page = _page_of(_text("constitution", "Garments", 0.99, label="Constitution"))
    assert _cell(page, "constitution") != "Garments"


def test_a_strip_of_guesses_does_not_speak_against_a_real_answer() -> None:
    lower = BBox(x0=0.0, y0=0.5, x1=1.0, y1=0.8)
    invented = {
        "person_name": ("Name", "Ravi Example", 0.01),
        "mobile_no": ("Mobile", "8123456789", 0.1),
        "email_id": ("Email", "ravi@example.org", 0.2),
        "pan": ("PAN", "ABCPE1234F", 0.1),
        "address_line1": ("Address", "77", 0.2),
        "gender": ("Gender", "Male", 0.99),
    }
    texts = [
        _text(key, value, sure, label=label).model_copy(update={"piece": lower})
        for key, (label, value, sure) in invented.items()
    ]
    page = _page_of(_text("gender", "Female", 0.99, label="Gender"), *texts)
    assert _cell(page, "gender") == "Female"


def _rows(*pages: SavedPage) -> dict[str | None, dict[str, str | None]]:
    """The cells of each address row, by the block it came from."""
    saved = SavedReadings(
        document_id="d",
        file_stem="scan",
        template_id=DEB.id,
        page_count=len(pages),
        owners=[PageOwner(page_index=p.index) for p in pages],
        asked=True,
        pages=list(pages),
    )
    template = asking_template(DEB)
    rows, plan, _ = _mapped(saved, observe_saved(saved, template), template, None)
    return {
        p.address_group: {k: v.value for k, v in row.items()}
        for p, row in zip(plan, rows, strict=True)
    }


def _home(key: str, value: str, label: str = "Address") -> TranscribedText:
    return _text(key, value, 0.99, label=label, section="Permanent Address")


def test_an_address_read_in_pieces_fills_the_lines_in_order() -> None:
    page = _page_of(
        _text("customer_name", "ASHA RAO", 0.99, label="Name"),
        _text("address_line1", "7", 0.99, label="Address", section="Residence"),
        _text("address_city", "PUNE", 0.99, label="City", section="Residence"),
        _home("address_line1", "HOUSE NO. 12"),
        _home("address_line1", "LANE NO. 4"),
        _home("address_line1", "OLD MARKET"),
        _home("address_line2", "SHANTIPURA"),
        _home("address_city", "NASHIK", "City"),
    )
    row = _rows(page)["permanent"]
    assert row["address_line1"] == "HOUSE NO. 12"
    assert row["address_line2"] == "LANE NO. 4, OLD MARKET"
    assert row["address_line3"] == "SHANTIPURA"


def test_lines_that_were_each_read_once_keep_their_place() -> None:
    page = _page_of(
        _text("address_line1", "7", 0.99, label="Address 1", section="Home"),
        _text("address_line2", "HILL ROAD", 0.99, label="Address 2", section="Home"),
        _text("address_line3", "KOTHI", 0.99, label="Address 3", section="Home"),
    )
    row = next(iter(_rows(page).values()))
    assert [row[f"address_line{n}"] for n in (1, 2, 3)] == ["7", "HILL ROAD", "KOTHI"]


def test_clear_labels_are_linked_when_the_model_named_no_field() -> None:
    page = _page_of(
        _text("address_line1", "7", 0.99, label="Address", section="Residence"),
        _text("address_city", "PUNE", 0.99, label="City", section="Residence"),
        _text(
            None,
            "B-2, STATION ROAD, CAMP",
            0.99,
            label="Office Address",
            section="Office",
        ),
        _text(None, "020-26123456", 0.99, label="Tel (O)", section="Office"),
        _text(None, "PUNE", 0.99, label="City", section="Office"),
    )
    row = _rows(page)["office"]
    assert (row["std_code"], row["landline_no"]) == ("020", "26123456")
    assert row["address_line1"] == "B-2"


def test_a_mobile_on_the_telephone_line_is_no_landline() -> None:
    page = _page_of(_text(None, "020-9000000001", 0.99, label="Tel (R)"))
    assert _cell(page, "landline_no") is None
    assert _cell(page, "mobile_no") == "9000000001"


def test_an_account_number_is_completed_from_another_page() -> None:
    first = _page_of(
        _text(None, "0012345678901/99887766", 0.99, label="A/c no"),
        _text(None, "55443322110099", 0.99, label="Savings A/c No"),
    )
    book = SavedPage(
        index=1,
        page_type="other",
        texts=[_text("savings_account_no", "Nq012345678901", 0.8, label="Account No")],
    )
    cells = next(iter(_rows(first, book).values()))
    assert cells["savings_account_no"] == "0012345678901"


def test_a_printed_heading_is_no_loan_type() -> None:
    heading = _text(None, "Home / Car Loan", 0.99, label="Type of Loan")
    assert _cell(_page_of(heading), "nature_of_facility_docs") is None


# --- the short prompts -------------------------------------------------------


def test_every_field_that_is_read_has_a_short_description() -> None:
    fields = readable_fields(asking_template(DEB))
    assert all(0 < len(f.short_description) <= 250 for f in fields)


def test_short_prompts_belong_to_the_second_look_method_only() -> None:
    fields = readable_fields(asking_template(DEB))
    long, short = (build_ask_messages(fields, short=flag) for flag in (False, True))
    assert sum(len(m["content"]) for m in short) < 0.5 * sum(
        len(m["content"]) for m in long
    )
    asking = _with_ask_fields(load_config())
    both = _with_second_look(asking)
    assert not asking.pipeline.layout.vision_localization.short_prompts
    assert both.pipeline.layout.vision_localization.short_prompts
    assert both.config_hash != asking.config_hash


def test_the_second_question_is_short_and_never_shows_the_first_answer() -> None:
    first = _text("mobile_no", "9000000007", 0.6, section="Contact")
    _, asked = _look(first, answer=SecondAnswer(NOT_VISIBLE))
    messages = build_second_look_messages(asked[0])
    text = " ".join(m["content"] for m in messages)
    assert len(text) < 1000 and "9000000007" not in text
    assert "Label: Cell" in text and "Heading: Contact" in text
