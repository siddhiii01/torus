"""Page-piece transcription: tiling, label matching, clean-up and failures."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from PIL import Image

from torus.config.schemas import FieldSpec, VisionLocalizationConfig
from torus.core.errors import ReaderError
from torus.core.models import BBox, TranscribedText
from torus.core.types import FieldType
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.general_vlm.transcription import (
    build_transcription_messages,
    carry_sections,
    fields_for_item,
    fields_for_label,
    locate_texts,
    parse_transcription,
    split_box,
    tile_boxes,
    unmatched_texts,
)


def _field(key: str, *labels: str) -> FieldSpec:
    return FieldSpec(
        key=key,
        excel_header=key.upper(),
        description="Synthetic field.",
        type=FieldType.TEXT,
        synonyms=list(labels),
    )


def _answer(*items: tuple[str, str, str | None]) -> str:
    return json.dumps(
        {"items": [{"section": s, "label": k, "value": v} for s, k, v in items]}
    )


def test_tiles_cover_the_page_and_overlap() -> None:
    tiles = tile_boxes(3, 2, 0.2)
    assert len(tiles) == 6
    assert (tiles[0].x0, tiles[0].y0) == (0.0, 0.0)
    assert tiles[-1].x1 == pytest.approx(1.0) and tiles[-1].y1 == pytest.approx(1.0)
    width = tiles[0].x1 - tiles[0].x0
    assert tiles[0].x1 - tiles[1].x0 == pytest.approx(0.2 * width)
    assert len(tile_boxes(1, 1, 0.2)) == 1


def test_labels_match_only_their_own_fields() -> None:
    fields = [
        _field("line1", "Address 1"),
        _field("line2", "Address 2"),
        _field("holder", "Name on the card"),
        _field("person", "Name on the card"),
    ]
    assert [f.key for f in fields_for_label("Address 2", fields)] == ["line2"]
    shared = fields_for_label("NAME ON THE CARD (Max. 19 characters)", fields)
    assert [f.key for f in shared] == ["holder", "person"]
    assert fields_for_label("Name of spouse", fields) == []


@pytest.mark.parametrize("close_ups", [True, False])
def test_model_is_told_not_to_fill_gaps_in_an_email(close_ups: bool) -> None:
    prompt = build_transcription_messages(close_ups=close_ups)[0]["content"]
    assert "only where one is visibly written" in prompt
    assert "a space where there is only a gap" in prompt
    # Three images of one strip must be explained, a single piece must not.
    assert ("three images of the same part" in prompt) is close_ups


def test_answers_are_kept_exactly_and_bad_json_is_an_error() -> None:
    written = ["-N.A.-", "A . TESTKU  MAR", "\u2714x", "M", "01 02 /990", "A|B"]
    text = _answer(
        *[("", "L", value) for value in written],
        ("", "B", None),
        ("", "B", " "),
        ("", "Date of Birth", "DD MM YYYY"),
    )
    assert [item.value for item in parse_transcription(text)] == written
    with pytest.raises(ReaderError):
        parse_transcription("not json")


class _Client:
    def __init__(self, replies: list[str | ReaderError]) -> None:
        self.replies = replies

    def complete_structured(self, *args: Any, **kwargs: Any) -> Completion:
        reply = self.replies.pop(0)
        if isinstance(reply, ReaderError):
            raise reply
        return Completion(reply)


def _run(replies: list[str | ReaderError], lines: list[str]) -> Any:
    reader = LocalVlmReader(client=cast(Any, _Client(replies)))
    return reader.transcribe_page_fields(
        Image.new("RGB", (100, 140), "white"),
        [_field("city", "City")],
        VisionLocalizationConfig(mode="transcribe", tile_rows=3, tile_cols=1),
        page_index=0,
        progress=lines.append,
    )


def test_all_different_values_are_kept_and_repeats_dropped() -> None:
    lines: list[str] = []
    batch = _run(
        [
            _answer(("Current Residence", "City", "PUNE")),
            _answer(("Current Residence", "City", "Pune"), ("Office", "City", "DELHI")),
            *[ReaderError("server down")] * 3,  # the piece, then its two halves
        ],
        lines,
    )
    assert [(f.value, f.section_id) for f in batch.fields] == [
        ("PUNE", "current_residence"),
        ("DELHI", "office"),
    ]
    assert batch.rejection_counts == {"request_failed": 2}
    assert "PUNE" not in "\n".join(lines) and "FAILED" in "\n".join(lines)


def test_every_piece_failing_raises() -> None:
    with pytest.raises(ReaderError):
        # The first piece is halved; then the server is taken to be down.
        _run([ReaderError("x")] * 5, [])


def test_failed_piece_is_read_again_as_two_halves() -> None:
    page = (_answer(("", "City", "PUNE")), _answer(("", "City", "DELHI")))
    batch = _run([_answer(), ReaderError("cut off"), *page, _answer()], [])
    assert [f.value for f in batch.fields] == ["PUNE", "DELHI"]
    assert batch.rejection_counts == {}


def test_halves_cover_the_piece_across_its_longer_side() -> None:
    whole = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
    wide = split_box(whole, (200, 100))
    assert [b.x0 for b in wide][0] == 0.0 and wide[1].x1 == pytest.approx(1.0)
    assert wide[0].x1 > wide[1].x0 and wide[0].y1 == 1.0
    assert split_box(whole, (100, 200))[0].x1 == 1.0


@pytest.mark.parametrize("size", [(300, 200), (200, 300)])
def test_every_piece_is_sent_as_a_square(size: tuple[int, int]) -> None:
    shapes: list[tuple[int, int]] = []

    class Client:
        def complete_structured(self, *args: Any, **kwargs: Any) -> Completion:
            shapes.append(kwargs["image"].size)
            return Completion(_answer())

    LocalVlmReader(client=cast(Any, Client())).transcribe_page_fields(
        Image.new("RGB", size, "white"),
        [_field("city", "City")],
        VisionLocalizationConfig(mode="transcribe", tile_rows=3, tile_cols=2),
        page_index=0,
    )
    assert len(shapes) == 6 and all(w == h for w, h in shapes)
    assert max(w for w, _ in shapes) < 200  # more cuts along the longer side


def _text(section: str, label: str, value: str, y0: float) -> TranscribedText:
    piece = BBox(x0=0.0, y0=y0, x1=1.0, y1=y0 + 0.5)
    return TranscribedText(section=section, label=label, value=value, piece=piece)


def test_section_is_carried_below_a_cut_only_when_the_overlap_proves_it() -> None:
    texts = [
        _text("Office", "City", "PUNE", 0.0),
        _text("", "City", "PUNE", 0.4),
        _text("null", "Phone", "2345678", 0.4),
        _text("Bank", "Branch", "MAIN", 0.4),
        _text("", "Other", "X", 0.4),
    ]
    assert [t.section for t in carry_sections(texts)] == [
        "Office",
        "Office",
        "Office",
        "Bank",
        "",
    ]
    assert [t.section for t in carry_sections(texts[2:3])] == [""]


def test_shape_finds_a_value_without_a_printed_label() -> None:
    mobile = _field("mobile", "Mobile").model_copy(
        update={"value_pattern": "[6-9][0-9]{9}"}
    )
    card = _field("card", "Card ID").model_copy(
        update={"value_pattern": "[A-Z]{3}[0-9]{7}", "value_pattern_any_label": True}
    )

    def keys(label: str, value: str) -> list[str]:
        return [f.key for f in fields_for_item(label, value, [mobile, card])]

    assert keys("", "98765 43210") == ["mobile"]
    assert keys("Friend's number", "9876543210") == []  # someone else's
    assert keys("Serial", "ABC1234567") == ["card"]
    assert keys("", "note 98765 43210") == []


def test_pin_is_taken_out_of_an_address_but_never_made_from_one() -> None:
    pin = _field("pin", "Address with PIN").model_copy(update={"type": FieldType.PIN})
    line = _field("line", "Address with PIN")

    def found(value: str) -> dict[str, str]:
        texts = [_text("", "Address with PIN", value, 0.0)]
        return {
            f.field_key: f.value for f in locate_texts(texts, [pin, line], page_index=0)
        }

    assert found("9 Mill Lane, Pune - 411 001") == {
        "pin": "411 001",
        "line": "9 Mill Lane, Pune - 411 001",
    }
    assert set(found("9 Mill Lane, 2nd floor")) == {"line"}
    assert found("4110O1")["pin"] == "4110O1"  # a misread PIN is still shown


def test_what_no_column_takes_is_listed_once() -> None:
    texts = [_text("", "Pet", "CAT", 0.0), _text("", "pet", "cat", 0.4)]
    left = unmatched_texts(texts, [_field("city", "City")], page_index=3)
    assert [(item.page_index, item.value) for item in left] == [(3, "CAT")]


@pytest.mark.parametrize(
    "printed", ["12. * Gender", "(4) Gender", "7) Gender", "Gender"]
)
def test_a_question_number_is_not_part_of_the_label(printed: str) -> None:
    fields = [_field("sex", "Gender"), _field("line2", "Address 2")]
    assert [f.key for f in fields_for_label(printed, fields)] == ["sex"]
    assert [f.key for f in fields_for_label("3. Address 2", fields)] == ["line2"]
    assert fields_for_label("3. Address 1", fields) == []


def test_a_mobile_number_on_the_email_line_is_a_mobile_number() -> None:
    email = _field("email", "E-mail").model_copy(update={"type": FieldType.EMAIL})
    mobile = _field("mobile", "Mobile").model_copy(
        update={"value_pattern": "[6-9][0-9]{9}"}
    )
    fields = [email, mobile]
    assert [f.key for f in fields_for_item("E-mail", "9876543210", fields)] == [
        "mobile"
    ]
    assert [f.key for f in fields_for_item("E-mail", "a@b.in", fields)] == ["email"]
