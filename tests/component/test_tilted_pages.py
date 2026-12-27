"""Strong tilt and unclear direction on synthetic pages."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw, ImageFont

from torus.config import load_config
from torus.config.schemas import OrientationConfig
from torus.preprocess import orientation
from torus.preprocess.deskew import deskew_image, detect_skew


def _form(lines: int = 26) -> Image.Image:
    page = Image.new("RGB", (1000, 1400), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=24)
    for row in range(lines):
        text = f"Applicant name and address line {row} city"
        draw.text((90, 80 + row * 48), text, fill="black", font=font)
    return page


@pytest.mark.parametrize("angle", [-40, -25, -8, 5, 20, 35])
def test_tilt_is_measured_and_undone(angle: int) -> None:
    config = load_config().pipeline.preprocess.deskew
    tilted = _form().rotate(-angle, expand=True, fillcolor="white")
    found = detect_skew(tilted, config)
    assert found.reason == "detected"
    assert found.angle_deg == pytest.approx(angle, abs=1.0)
    left = detect_skew(deskew_image(tilted, found.angle_deg), config)
    assert abs(left.angle_deg) <= 1.0


@pytest.mark.parametrize("lines", [2, 5, 26])
def test_a_straight_page_is_never_turned_by_a_wide_angle(lines: int) -> None:
    config = load_config().pipeline.preprocess.deskew
    assert abs(detect_skew(_form(lines), config).angle_deg) < 1.0


def _scores(
    monkeypatch: pytest.MonkeyPatch, scores: dict[int, int | None]
) -> list[int]:
    read: list[int] = []

    def fake(_image: object, direction: int, _words: object) -> int | None:
        read.append(direction)
        return scores[direction]

    monkeypatch.setattr(orientation, "_orientation_text_score", fake)
    return read


def test_the_other_directions_are_tried_when_the_likely_ones_are_unclear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = _scores(monkeypatch, {0: 9, 180: 0, 90: 1, 270: 1})
    result = orientation.detect_orientation(
        _form(), OrientationConfig(), vocabulary=["applicant"]
    )
    assert result.agreed and result.candidates_for_reading == (0,)
    assert sorted(read) == [0, 90, 180, 270]


def test_no_clear_direction_leaves_the_page_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _scores(monkeypatch, {0: 3, 180: 2, 90: 2, 270: 3})
    result = orientation.detect_orientation(
        _form(), OrientationConfig(), vocabulary=["applicant"]
    )
    assert result.candidates_for_reading != (90,)
    assert len(result.candidates_for_reading) > 1 or result.agreed
