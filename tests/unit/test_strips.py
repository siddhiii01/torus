"""Full-width strips, scans kept whole, and values read twice (synthetic)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image, ImageDraw

from torus.config.schemas import (
    FieldSpec,
    PerspectiveConfig,
    VisionLocalizationConfig,
)
from torus.core.models import BBox, TranscribedText, ValidationContext
from torus.core.types import FieldType
from torus.preprocess.perspective import detect_perspective
from torus.preprocess.strips import strip_boxes
from torus.readers.document_vlm.local_client import LocalDocumentVlmClient
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.general_vlm.transcription import drop_cut_answers, locate_texts
from torus.validate.registry import run_validators


def _lined_page(step: int = 50, walls: bool = False) -> Image.Image:
    """Dark text lines 30 px high with 20 px gaps, optionally in a table."""
    page = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(page)
    for y in range(10, 980, step):
        draw.rectangle((60, y, 740, y + 29), fill="black")
    if walls:
        draw.line((40, 0, 40, 999), fill="black", width=3)
        draw.line((760, 0, 760, 999), fill="black", width=3)
    return page


@pytest.mark.parametrize("walls", [False, True])
def test_strips_are_full_width_overlap_and_never_cut_a_line(walls: bool) -> None:
    page = _lined_page(walls=walls)
    dark = np.asarray(page.convert("L"))[:, 60:740] < 100
    boxes = strip_boxes(page, 4, 0.2)
    assert len(boxes) == 4 and all((b.x0, b.x1) == (0.0, 1.0) for b in boxes)
    assert (boxes[0].y0, boxes[-1].y1) == (0.0, 1.0)
    for upper, lower in zip(boxes, boxes[1:], strict=False):
        assert lower.y0 < upper.y1  # at least one row is in both
        for edge in (upper.y1, lower.y0):
            assert not dark[round(edge * 1000)].any()


def _noise() -> Image.Image:
    """Writing everywhere: short dark dashes and no empty row."""
    rows = np.full((1000, 800), 255, np.uint8)
    rng = np.random.default_rng(1)
    for x in range(0, 800, 40):
        for y in range(int(rng.integers(0, 12)), 1000, 14):
            rows[y : y + 10, x : x + 25] = 0
    return Image.fromarray(rows).convert("RGB")


def test_page_without_gaps_is_still_covered_with_more_overlap() -> None:
    full = strip_boxes(_noise(), 4, 0.2)
    lined = strip_boxes(_lined_page(), 4, 0.2)
    assert (full[0].y0, full[-1].y1) == (0.0, 1.0)
    assert full[0].y1 - full[1].y0 > lined[0].y1 - lined[1].y0
    assert len(strip_boxes(Image.new("RGB", (3, 3)), 1, 0.2)) == 1


def _tilted_frame(outside: str) -> Image.Image:
    page = Image.new("RGB", (800, 1000), outside)
    corners = [(80, 60), (740, 120), (720, 900), (60, 860)]
    ImageDraw.Draw(page).polygon(corners, fill="white", outline="black", width=6)
    return page


def test_table_border_on_a_scan_is_not_taken_for_the_paper() -> None:
    scan = detect_perspective(_tilted_frame("white"), PerspectiveConfig())
    photo = detect_perspective(_tilted_frame((70, 60, 50)), PerspectiveConfig())
    assert scan.reason == "paper_outside"
    assert photo.reason == "detected"


def _text(
    value: str, y0: float, label: str = "Card No", sec: str = ""
) -> TranscribedText:
    piece = BBox(x0=0.0, y0=y0, x1=1.0, y1=y0 + 0.4)
    return TranscribedText(section=sec, label=label, value=value, piece=piece)


def test_whole_answer_beats_the_same_answer_cut_short() -> None:
    whole, cut = _text("AB-123456789", 0.0), _text("AB-123456", 0.3)
    assert drop_cut_answers([cut, whole]) == [whole]
    assert drop_cut_answers([_text("456789", 0.3), whole]) == [whole]


def test_different_answers_are_never_dropped() -> None:
    whole = _text("AB-123456789", 0.0)
    for other in (
        _text("AB-123456", 0.6),  # pieces do not overlap: another row
        _text("AB-123456", 0.0),  # same piece: two rows were seen
        _text("AB-123450", 0.3),  # a different reading: left to the checks
        _text("AB-123456", 0.3, label="Old Card No"),
        _text("AB1", 0.3),  # too short to be sure
    ):
        assert len(drop_cut_answers([whole, other])) == 2
    home, office = _text("LAKE ROAD", 0.0, sec="Home"), _text("LAKE", 0.3, sec="Office")
    assert len(drop_cut_answers([home, office])) == 2


def test_email_is_found_by_its_shape_and_written_without_spaces() -> None:
    field = FieldSpec(
        key="mail",
        excel_header="Mail",
        description="d",
        type=FieldType.EMAIL,
        value_pattern="[A-Z0-9_+]{3,}@[A-Z0-9]{4,}",
        value_pattern_any_label=True,
    )
    texts = [_text("jane doe @ example.com", 0.0, label="Years employed")]
    found = locate_texts(texts, [field], page_index=0)
    assert [item.value for item in found] == ["janedoe@example.com"]


@pytest.mark.parametrize(
    ("number", "valid"),
    [("23456789", True), ("2345678", True), ("03323456789", True), ("12345", False)],
)
def test_landline_without_its_std_code_is_valid(number: str, valid: bool) -> None:
    context = ValidationContext(column_key="landline")
    assert (
        all(r.passed for r in run_validators(["indian_landline"], number, context))
        is valid
    )


def test_strip_and_two_close_ups_go_in_one_request() -> None:
    requests: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    names: list[str] = []

    class Client:
        def complete_structured(self, *args: Any, **kwargs: Any) -> object:
            more = [image.size for image in kwargs["more_images"]]
            requests.append((kwargs["image"].size, more))
            return SimpleNamespace(text='{"items": []}', done_reason="stop")

    city = FieldSpec(key="c", excel_header="City", description="d", type=FieldType.TEXT)
    LocalVlmReader(client=cast(Any, Client())).transcribe_page_fields(
        _lined_page(),
        [city],
        VisionLocalizationConfig(mode="transcribe", cut="strips", tile_rows=4),
        page_index=0,
        on_image=lambda name, *_: names.append(name),
    )
    assert len(requests) == 4 and len(names) == 12
    for (width, height), more in requests:
        assert width == 800 and height < width  # no white margin around a strip
        assert len(more) == 2 and all(w == h < width for w, h in more)


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_client_sends_every_image_in_order(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = LocalDocumentVlmClient("http://127.0.0.1:9", model="m", path=path)
    images = [Image.new("RGB", (8, 8), c) for c in ("red", "green", "blue")]
    build = client._ollama_payload if "api" in path else client._openai_payload
    payload: Any = build(
        [{"role": "user", "content": "x"}], images=images, format_schema=None
    )
    message = payload["messages"][0]
    sent = message["images"] if "api" in path else message["content"][1:]
    assert len(sent) == 3 and len({str(item) for item in sent}) == 3
