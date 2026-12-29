"""Measuring which box of a printed row is ticked (drawn, synthetic rows)."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from torus.config import load_config
from torus.core.models import BBox, TranscribedText
from torus.layout.tick_row import marked_choice, usual_line_height
from torus.service.ticks import measure_ticks

W, H = 1000, 800
LINE = 26
LABEL = BBox(x0=0.10, y0=400 / H, x1=0.18, y1=(400 + LINE) / H)
FIELD = load_config().template("deb_v1").field("gender")
WHOLE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def _row(*ticked: int, boxes: int = 2, ink: int = 0, pitch: int = 90) -> Image.Image:
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    for n in range(boxes):
        x = 200 + n * pitch
        draw.rectangle((x, 399, x + 28, 427), outline=(ink,) * 3, width=2)
        if n in ticked:
            draw.line((x + 5, 412, x + 12, 422, x + 60, 392), fill=(ink,) * 3, width=4)
    return image


@pytest.mark.parametrize("ink", [0, 120])
@pytest.mark.parametrize("ticked", [0, 1])
def test_the_marked_box_is_found_in_dark_and_pale_print(ticked: int, ink: int) -> None:
    found = marked_choice(_row(ticked, ink=ink), LABEL, LINE / H, 2)
    assert found is not None
    assert found[0] == ticked


def test_no_answer_without_exactly_one_mark() -> None:
    assert marked_choice(_row(), LABEL, LINE / H, 2) is None
    assert marked_choice(_row(0, 1), LABEL, LINE / H, 2) is None


def test_no_answer_when_the_boxes_are_not_the_choices() -> None:
    assert marked_choice(_row(0, boxes=1), LABEL, LINE / H, 2) is None
    assert marked_choice(Image.new("RGB", (W, H), "white"), LABEL, LINE / H, 2) is None


def test_one_tall_scribble_does_not_change_the_line_height() -> None:
    small = BBox(x0=0.1, y0=0.1, x1=0.2, y1=0.12)
    tall = BBox(x0=0.1, y0=0.1, x1=0.2, y1=0.5)
    words = [("Title", small), ("Name", small), ("Scribble", tall)]
    assert usual_line_height(words) == pytest.approx(0.02)
    assert usual_line_height([]) == 0.0


def _measure(section: str, read: str) -> tuple[list[str], list[str], int]:
    assert FIELD is not None
    beside = BBox(x0=0.5, y0=LABEL.y0, x1=0.6, y1=LABEL.y1)
    texts = [
        TranscribedText(
            section=section,
            label="Nationality",
            value="Synthetic",
            piece=WHOLE,
            value_box=beside,
        ),
        TranscribedText(section=section, label="Gender", value=read, piece=WHOLE),
    ]
    on_page = [("Gender", LABEL), ("Nationality", beside)]
    kept, replaced, count = measure_ticks(texts, _row(0), on_page, [FIELD])
    genders = [t.value for t in kept if t.label == "Gender"]
    return genders, [t.value for t in replaced], count


def test_a_measured_tick_replaces_another_reading_of_its_section() -> None:
    assert _measure("Personal Details", "F") == (["M"], ["F"], 1)


def test_the_same_choice_in_other_words_stays() -> None:
    assert _measure("Personal Details", "Male") == (["Male", "M"], [], 1)


def test_a_tick_of_an_unknown_section_is_not_used() -> None:
    assert _measure("2", "F") == (["F"], [], 0)
