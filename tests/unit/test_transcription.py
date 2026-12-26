"""Page-piece transcription: tiling, label matching, clean-up and failures."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from PIL import Image

from torus.config.schemas import FieldSpec, VisionLocalizationConfig
from torus.core.errors import ReaderError
from torus.core.types import FieldType
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.general_vlm.transcription import (
    fields_for_label,
    parse_transcription,
    tile_boxes,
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


def test_answers_are_kept_exactly_and_bad_json_is_an_error() -> None:
    written = ["-N.A.-", "V . MUNUS  WAMY", "\u2714x", "M", "16 03 /971", "A|B"]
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
            ReaderError("server down"),
        ],
        lines,
    )
    assert [(f.value, f.section_id) for f in batch.fields] == [
        ("PUNE", "current_residence"),
        ("DELHI", "office"),
    ]
    assert batch.rejection_counts == {"request_failed": 1}
    assert "PUNE" not in "\n".join(lines) and "FAILED" in "\n".join(lines)


def test_every_piece_failing_raises() -> None:
    with pytest.raises(ReaderError):
        _run([ReaderError("x"), ReaderError("x"), ReaderError("x")], [])
