"""Unit tests for orientation helpers (P2.2)."""

from __future__ import annotations

from types import SimpleNamespace

from PIL import Image, ImageDraw

from torus.core.types import OrientationDegrees
from torus.preprocess.orientation import (
    OrientationResult,
    _candidates_for_reading,
    _orientation_text_score,
    _rotate_cw,
    classic_orientation,
    classifier_orientation,
    detect_orientation,
    upright_image,
)


def _text_page(
    *,
    width: int = 400,
    height: int = 560,
    lines: tuple[str, ...] = ("ALPHA LINE", "BETA VALUE", "GAMMA CODE"),
) -> Image.Image:
    image = Image.new("RGB", (width, height), color=(250, 250, 248))
    draw = ImageDraw.Draw(image)
    y = 40
    for line in lines:
        draw.text((36, y), line, fill=(10, 10, 10))
        y += 48
    return image


def test_rotate_cw_roundtrip_sizes() -> None:
    image = Image.new("RGB", (100, 200), color=(255, 255, 255))
    rotated = _rotate_cw(image, 90)
    assert rotated.size == (200, 100)
    back = _rotate_cw(rotated, 270)
    assert back.size == (100, 200)


def test_candidates_for_reading_agreed() -> None:
    assert _candidates_for_reading(0, 0) == (0,)
    assert _candidates_for_reading(90, 90) == (90,)


def test_candidates_for_reading_disagree_keeps_both() -> None:
    assert _candidates_for_reading(0, 180) == (0, 180)
    assert _candidates_for_reading(90, 270) == (90, 270)


def test_upright_image_undoes_cw_rotation() -> None:
    upright = _text_page()
    rotated = _rotate_cw(upright, 90)
    restored = upright_image(rotated, 90)
    assert restored.size == upright.size


def test_classic_and_classifier_on_upright_text() -> None:
    image = _text_page()
    classic, _ = classic_orientation(image)
    classifier, _ = classifier_orientation(image)
    assert classic == 0
    assert classifier == 0


def test_detect_orientation_result_shape() -> None:
    image = _text_page()
    result = detect_orientation(image)
    assert isinstance(result, OrientationResult)
    assert result.classic in (0, 90, 180, 270)
    assert result.classifier in (0, 90, 180, 270)
    assert result.agreed == (result.classic == result.classifier)
    assert len(result.candidates_for_reading) >= 1
    for degrees in result.candidates_for_reading:
        assert degrees in (0, 90, 180, 270)


def test_ocr_vocabulary_scoring_uses_local_tesseract_words(
    monkeypatch,
) -> None:
    monkeypatch.setattr("torus.preprocess.orientation.find_binary", lambda: "tesseract")
    monkeypatch.setattr(
        "torus.preprocess.orientation.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout=b"Applicant name and date of birth",
        ),
    )

    score = _orientation_text_score(
        _text_page(), 0, ("Applicant Name", "Date of birth", "Mobile number")
    )

    assert score == 4


def test_orientation_requires_clear_ocr_margin_before_rotating(monkeypatch) -> None:
    monkeypatch.setattr(
        "torus.preprocess.orientation.classic_orientation", lambda _image: (180, 0.9)
    )
    monkeypatch.setattr(
        "torus.preprocess.orientation.classifier_orientation",
        lambda _image: (0, 0.9),
    )
    monkeypatch.setattr(
        "torus.preprocess.orientation._orientation_text_score",
        lambda _image, orientation, _vocabulary: 4 if orientation == 180 else 3,
    )

    result = detect_orientation(_text_page(), vocabulary=("applicant", "name"))

    assert result.agreed is False
    assert result.candidates_for_reading == (0, 180)


def test_orientation_does_not_rotate_when_ocr_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "torus.preprocess.orientation.classic_orientation", lambda _image: (180, 0.9)
    )
    monkeypatch.setattr(
        "torus.preprocess.orientation.classifier_orientation",
        lambda _image: (0, 0.9),
    )
    monkeypatch.setattr(
        "torus.preprocess.orientation._orientation_text_score",
        lambda _image, _orientation, _vocabulary: None,
    )

    result = detect_orientation(_text_page(), vocabulary=("applicant", "name"))

    assert result.agreed is False
    assert result.candidates_for_reading == (0, 180)


def test_forced_disagreement_exposes_both_candidates() -> None:
    """Merge logic keeps both orientations when detectors disagree."""
    classic: OrientationDegrees = 90
    classifier: OrientationDegrees = 270
    candidates = _candidates_for_reading(classic, classifier)
    assert candidates == (90, 270)
    result = OrientationResult(
        classic=classic,
        classifier=classifier,
        classic_score=0.8,
        classifier_score=0.7,
        agreed=False,
        candidates_for_reading=candidates,
    )
    assert result.agreed is False
    assert result.candidates_for_reading == (90, 270)
