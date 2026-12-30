"""A second reading of doubtful answers: when, how it is asked, what it changes."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from PIL import Image

from torus.cli import _with_second_look
from torus.config import load_config
from torus.config.schemas import VisionLocalizationConfig
from torus.core.errors import ReaderError
from torus.core.models import BBox, TranscribedText
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.general_vlm.second_look import (
    EMPTY,
    FAILED,
    NOT_VISIBLE,
    READ,
    READ_RULES,
    UNCLEAR,
    Question,
    SecondAnswer,
    build_second_look_messages,
    parse_second_answer,
    pictures,
)
from torus.service.readings import SavedPage, SavedReadings, readable_fields, rebuild
from torus.service.second_look import find_doubts, find_labels, look_twice

CONFIG = load_config()
TEMPLATE = CONFIG.template("deb_v1").model_copy(
    update={"only_written": False, "min_model_confidence": 0.0}
)
TOP = BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.3)
NEXT = BBox(x0=0.0, y0=0.25, x1=1.0, y1=0.55)
LABEL_AT = BBox(x0=0.05, y0=0.10, x1=0.12, y1=0.115)
WORDS = [("Mobile", BBox(x0=0.05, y0=0.10, x1=0.09, y1=0.115))] + [
    ("No.", BBox(x0=0.095, y0=0.10, x1=0.12, y1=0.115))
]
IMAGE = Image.new("RGB", (1000, 1400), "white")


def _text(
    value: str, *, sure: float = 0.99, label: str = "Mobile No.", piece: BBox = TOP
) -> TranscribedText:
    return TranscribedText(label=label, value=value, piece=piece, model_confidence=sure)


def _page(*texts: TranscribedText, index: int = 0, **more: Any) -> SavedPage:
    return SavedPage(
        index=index, page_type="application_form", texts=list(texts), **more
    )


def _look(
    *pages: SavedPage, answers: list[SecondAnswer]
) -> tuple[list[SavedPage], list[Question]]:
    asked: list[Question] = []
    left = iter(answers)

    def ask(index: int, questions: Any) -> list[SecondAnswer]:
        asked.extend(questions)
        return [next(left) for _ in questions]

    changed = look_twice(
        {p.index: p for p in pages},
        {p.index: IMAGE for p in pages},
        TEMPLATE,
        ask,
        below=0.9,
        find_words=lambda image: WORDS,
    )
    return [changed.get(p.index, p) for p in pages], asked


def _cell(*pages: SavedPage, key: str = "mobile_no") -> Any:
    saved = SavedReadings(
        file_stem="synthetic",
        document_id="d",
        template_id=TEMPLATE.id,
        page_count=len(pages),
        owners=[PageOwner(page_index=p.index) for p in pages],
        pages=list(pages),
    )
    return rebuild(saved, TEMPLATE, config_hash="x", by_rule=True).rows[0][key]


def _reasons(*pages: SavedPage) -> list[set[str]]:
    found = find_doubts(pages, TEMPLATE, below=0.9)
    return [doubt.reasons for group in found.values() for doubt in group]


# --- when -------------------------------------------------------------------


def test_a_sound_sure_answer_is_not_asked_again() -> None:
    assert _reasons(_page(_text("9000000001"))) == []
    assert _reasons(_page(_text("NA", sure=0.2))) == []
    assert _reasons(_page(_text("900000000"), doubtful=True)) == []


def test_each_reason_for_a_second_look() -> None:
    assert _reasons(_page(_text("900000000"))) == [{"check failed"}]
    assert _reasons(_page(_text("9000000001", sure=0.6))) == [{"model unsure"}]
    both = _reasons(_page(_text("9000000001")), _page(_text("9000000007"), index=1))
    assert both == [{"read differently elsewhere"}] * 2
    blank = TranscribedText(label="Mobile No.", value="", piece=TOP)
    assert _reasons(_page(empty=[blank])) == [{"label without an answer"}]
    # Clearly different numbers are two facts, not one badly read.
    assert not _reasons(_page(_text("9000000001")), _page(_text("8123456789"), index=1))


def test_one_row_seen_in_two_strips_is_asked_once_two_rows_twice() -> None:
    twice = _page(_text("9000000001"), _text("9000000007", piece=NEXT))
    assert len(_reasons(twice)) == 1
    rows = _page(_text("900000001"), _text("812345678"))
    assert len(_reasons(rows)) == 2


# --- how it is asked --------------------------------------------------------


def test_every_checked_column_has_a_writing_rule() -> None:
    used = {name for f in readable_fields(TEMPLATE) for name in f.validators}
    assert used <= set(READ_RULES)


def test_the_first_reading_is_never_shown_to_the_model() -> None:
    _, asked = _look(
        _page(_text("900000009")), answers=[SecondAnswer(READ, "9000000009", 0.95)]
    )
    prompt = json.dumps(build_second_look_messages(asked[0]))
    assert "900000009" not in prompt
    assert "Mobile No." in prompt and "Indian mobile number" in prompt


def test_close_ups_are_narrower_than_the_first_reading() -> None:
    band, close, located = pictures(LABEL_AT, None, TOP)
    assert located and band.y0 < LABEL_AT.y0 and band.y1 > LABEL_AT.y1
    assert band.y1 - band.y0 < 0.1
    assert all(box.x1 - box.x0 < 0.4 for box in close)
    assert close[0].x0 < LABEL_AT.x1 < close[0].x1
    # At the right edge the pictures stay on the page.
    edge = BBox(x0=0.9, y0=0.97, x1=0.99, y1=0.99)
    band, close, _ = pictures(edge, None, TOP)
    assert all(0.0 <= b.x0 < b.x1 <= 1.0 and b.y1 <= 1.0 for b in (band, *close))
    assert pictures(None, None, TOP)[2] is False


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        ('{"found":"answer","value":"9000000001"}', READ),
        ('{"found":"answer","value":"90000?0001"}', UNCLEAR),
        ('{"found":"answer","value":null}', UNCLEAR),
        ('{"found":"empty","value":null}', EMPTY),
        ('{"found":"not_visible","value":"9000000001"}', NOT_VISIBLE),
    ],
)
def test_replies(reply: str, outcome: str) -> None:
    answer = parse_second_answer(reply, [(reply, 0.8)])
    assert answer.outcome == outcome
    assert (answer.confidence == 0.8) is (outcome == READ)


def test_a_bad_reply_is_an_error() -> None:
    for reply in ("no json", "[]", '{"found":"maybe","value":"1"}'):
        with pytest.raises(ReaderError):
            parse_second_answer(reply)


def test_reader_sends_three_pictures_and_survives_a_failure() -> None:
    sent: list[int] = []

    class Client:
        def complete_structured(self, *args: Any, **kwargs: Any) -> Completion:
            sent.append(1 + len(kwargs["more_images"]))
            if len(sent) == 2:
                raise ReaderError("server busy")
            return Completion('{"found":"answer","value":"9000000001"}')

    band, close, located = pictures(LABEL_AT, None, TOP)
    question = Question("Mobile No.", "", "a number", band, close, located)
    answers = LocalVlmReader(client=cast(Any, Client())).look_again(
        IMAGE, [question] * 3, VisionLocalizationConfig(mode="transcribe"), page_index=0
    )
    assert sent == [3, 3, 3]
    assert [a.outcome for a in answers] == [READ, FAILED, READ]


# --- what it changes --------------------------------------------------------


def test_a_sound_second_reading_replaces_one_that_failed_its_check() -> None:
    (page,), _ = _look(
        _page(_text("900000001", sure=0.97)),
        answers=[SecondAnswer(READ, "9000000001", 0.92)],
    )
    cell = _cell(page)
    assert cell.value == "9000000001"
    assert cell.status is FieldStatus.NEEDS_REVIEW
    assert "SECOND LOOK" in cell.reason and "900000001" in cell.reason


def test_a_second_reading_cannot_spoil_a_sound_answer() -> None:
    (page,), _ = _look(
        _page(_text("9000000001", sure=0.8)),
        answers=[SecondAnswer(READ, "900000001", 0.99)],
    )
    assert _cell(page).value == "9000000001"


def test_of_two_sound_readings_the_surer_one_wins() -> None:
    for first, second, wanted in ((0.6, 0.9, "9000000007"), (0.8, 0.5, "9000000001")):
        (page,), _ = _look(
            _page(_text("9000000001", sure=first)),
            answers=[SecondAnswer(READ, "9000000007", second)],
        )
        cell = _cell(page)
        assert cell.value == wanted and cell.status is FieldStatus.NEEDS_REVIEW


def test_the_second_look_settles_two_strips_that_disagree() -> None:
    (page,), asked = _look(
        _page(_text("9000000001"), _text("9000000007", piece=NEXT)),
        answers=[SecondAnswer(READ, "9000000007", 0.95)],
    )
    assert len(asked) == 1
    assert [t.second_look for t in page.texts] == ["doubted", "same"]
    assert _cell(page).value == "9000000007"


@pytest.mark.parametrize(
    ("answer", "state"),
    [
        (SecondAnswer(UNCLEAR, "90000?0001"), "unclear"),
        (SecondAnswer(EMPTY), "unclear"),
        (SecondAnswer(NOT_VISIBLE), None),
        (SecondAnswer(FAILED), None),
        (SecondAnswer(READ, "8123456789", 0.99), None),  # another row
    ],
)
def test_other_outcomes_keep_the_first_reading(
    answer: SecondAnswer, state: str | None
) -> None:
    (page,), _ = _look(_page(_text("9000000001", sure=0.5)), answers=[answer])
    assert [(t.value, t.second_look) for t in page.texts] == [("9000000001", state)]
    assert _cell(page).value == "9000000001"


def test_an_empty_label_is_filled_only_by_a_sound_sure_answer() -> None:
    blank = TranscribedText(label="Mobile No.", value="", piece=TOP)
    for answer, count in (
        (SecondAnswer(READ, "9000000001", 0.95), 1),
        (SecondAnswer(READ, "9000000001", 0.5), 0),
        (SecondAnswer(READ, "90001", 0.99), 0),
        (SecondAnswer(EMPTY), 0),
    ):
        (page,), _ = _look(_page(empty=[blank]), answers=[answer])
        assert len(page.texts) == count


def test_an_answer_is_not_asked_a_third_time() -> None:
    (page,), _ = _look(
        _page(_text("900000001")), answers=[SecondAnswer(READ, "900000001", 0.95)]
    )
    assert page.texts[0].second_look == "same" and page.requests == 1
    assert not _reasons(page)


def test_off_by_default_and_switched_on_by_the_option() -> None:
    assert not CONFIG.pipeline.layout.vision_localization.second_look
    on = _with_second_look(CONFIG).pipeline.layout.vision_localization
    assert on.second_look and on.mode == CONFIG.pipeline.layout.vision_localization.mode


def _at(y: float, word: str) -> tuple[str, BBox]:
    return word, BBox(x0=0.1, y0=y, x1=0.2, y1=y + 0.01)


def test_neighbours_tell_a_repeated_label_apart() -> None:
    words = [_at(0.05, "Applicant"), _at(0.08, "Mobile"), _at(0.15, "Occupation")]
    words += [_at(0.18, "Mobile")]
    texts = [
        _text("ASHA TEST", label="Applicant"),
        _text("9000000001", label="Mobile"),
        _text("FARMER", label="Occupation"),
        _text("9000000002", label="Mobile"),
    ]
    labels = find_labels(texts, words)
    assert round(labels[1].y0, 2) == 0.08 and round(labels[3].y0, 2) == 0.18
    # Without neighbours, places far apart are both possible: neither is chosen.
    far = [_at(0.05, "Mobile"), _at(0.25, "Mobile")]
    assert find_labels([texts[1]], far) == {}
    # A few rows below each other are shown together.
    near = find_labels([texts[1]], [_at(0.05, "Mobile"), _at(0.08, "Mobile")])
    assert (near[0].y0, near[0].y1) == pytest.approx((0.05, 0.09))


def test_a_guess_gives_way_to_a_sound_reading_of_a_known_place() -> None:
    sound = SecondAnswer(READ, "8123456789", 0.95)
    (page,), _ = _look(_page(_text("9000000001", sure=0.3)), answers=[sound])
    assert _cell(page).value == "8123456789"
    # Unsure itself: set aside, kept in the readings file, and not used.
    unsure = SecondAnswer(READ, "8123456789", 0.6)
    (page,), _ = _look(_page(_text("9000000001", sure=0.3)), answers=[unsure])
    assert _cell(page).value == "9000000001"
    assert [text.value for text in page.set_aside] == ["8123456789"]


def test_a_label_spelled_by_words_of_two_columns_is_not_a_place() -> None:
    words = [
        ("Mobile", BBox(x0=0.05, y0=0.1, x1=0.1, y1=0.11)),
        ("No", BBox(x0=0.9, y0=0.1, x1=0.95, y1=0.11)),
    ]
    assert find_labels([_text("9000000001", label="Mobile No")], words) == {}


def test_a_value_also_read_at_another_place_wins() -> None:
    first = _text("9000000001", sure=0.95).model_copy(update={"second_look": "doubted"})
    second = _text("9000000007", sure=0.93).model_copy(
        update={"second_look": "changed"}
    )
    assert _cell(_page(first, second)).value == "9000000001"
    other = _page(_text("9000000007"), index=1)
    assert _cell(_page(first, second), other).value == "9000000007"
