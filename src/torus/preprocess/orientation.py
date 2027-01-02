"""Page orientation detection (0/90/180/270).

Two independent estimators run on every page:

* **classic** — morphological horizontal structure + per-line ink asymmetry
* **classifier** — gradient energy, run-length stats, and band asymmetry

When they agree, the page image is rotated upright. When they disagree, the
pixels stay as ingested and both candidate orientations are kept so later
readers can try each view.
"""

from __future__ import annotations

import io
import subprocess
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from torus.classify.text_cues import normalize_text
from torus.config.schemas import OrientationConfig
from torus.core.models import Page
from torus.core.types import OrientationDegrees
from torus.readers.tesseract.printed import find_binary

_ORIENTATIONS: tuple[OrientationDegrees, ...] = (0, 90, 180, 270)


class OrientationResult(BaseModel):
    """Outcome of classic + classifier orientation detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    classic: OrientationDegrees
    classifier: OrientationDegrees
    classic_score: float = Field(ge=0.0)
    classifier_score: float = Field(ge=0.0)
    agreed: bool
    candidates_for_reading: tuple[OrientationDegrees, ...] = Field(min_length=1)


def detect_orientation(
    image: Image.Image,
    config: OrientationConfig | None = None,
    *,
    vocabulary: Sequence[str] = (),
) -> OrientationResult:
    """Use geometry to choose an axis, then local OCR to resolve its direction.

    A page is only rotated when the OCR vocabulary score has a clear lead. When
    the likeliest directions do not give one, the remaining directions are read
    too. If Tesseract, readable words, or a clear margin is unavailable, preserve
    the ingested pixels.
    """
    cfg = config if config is not None else OrientationConfig()
    if not cfg.enabled:
        return OrientationResult(
            classic=0,
            classifier=0,
            classic_score=0.0,
            classifier_score=0.0,
            agreed=True,
            candidates_for_reading=(0,),
        )

    classic, classic_score = classic_orientation(image)
    classifier, classifier_score = classifier_orientation(image)
    same_axis = int(classic) % 180 == int(classifier) % 180
    axis = int(classic) % 180
    candidates = (
        (cast(OrientationDegrees, axis), cast(OrientationDegrees, axis + 180))
        if same_axis
        else _candidates_for_reading(classic, classifier)
    )
    if vocabulary:
        scores: dict[OrientationDegrees, int] = {}
        # The likeliest directions first: most pages need no more than those.
        rest = tuple(o for o in _ORIENTATIONS if o not in candidates)
        for group in (candidates, rest):
            if not group:
                break
            # Two Tesseract processes at most, so a page costs one read's time.
            with ThreadPoolExecutor(max_workers=2) as pool:
                found = list(
                    pool.map(
                        lambda o: _orientation_text_score(image, o, vocabulary), group
                    )
                )
            for orientation, score in zip(group, found, strict=True):
                if score is not None:
                    scores[orientation] = score
            if len(scores) < 2:
                break  # no Tesseract, or it failed: reading more will not help
            clear = _clear_winner(scores)
            if clear is not None:
                return OrientationResult(
                    classic=clear,
                    classifier=clear,
                    classic_score=classic_score,
                    classifier_score=classifier_score,
                    agreed=True,
                    candidates_for_reading=(clear,),
                )
    agreed = classic == 0 and classifier == 0
    return OrientationResult(
        classic=classic,
        classifier=classifier,
        classic_score=classic_score,
        classifier_score=classifier_score,
        agreed=agreed,
        candidates_for_reading=candidates,
    )


def _clear_winner(
    scores: dict[OrientationDegrees, int],
) -> OrientationDegrees | None:
    """The direction in which clearly more known form words can be read."""
    first, second = sorted(scores, key=lambda o: scores[o], reverse=True)[:2]
    lead = scores[first] - scores[second]
    return first if scores[first] >= 2 and lead >= 2 else None


def _orientation_text_score(
    image: Image.Image,
    orientation: OrientationDegrees,
    vocabulary: Sequence[str],
) -> int | None:
    """Count configured vocabulary words recognized in one rotated preview."""
    binary = find_binary()
    if binary is None or not vocabulary:
        return None

    preview = _rotate_cw(image, orientation)
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    preview.save(encoded, format="PNG")
    try:
        result = subprocess.run(
            [binary, "stdin", "stdout", "--psm", "6"],
            input=encoded.getvalue(),
            capture_output=True,
            # timeout=8.0: too short when several pages are cleaned at the same time;
            # a turned page then stayed turned.
            timeout=60.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None

    words = set(normalize_text(result.stdout.decode("utf-8", errors="replace")).split())
    expected = {
        word
        for phrase in vocabulary
        for word in normalize_text(phrase).split()
        if len(word) >= 3
    }
    return len(words & expected)


def classic_orientation(image: Image.Image) -> tuple[OrientationDegrees, float]:
    """Classic detector: closed projection structure + vertical ink mass."""
    scores = {
        degrees: _classic_score(gray, mask)
        for degrees, gray, mask in _upright_views(image)
    }
    best = max(_ORIENTATIONS, key=lambda d: scores[d])
    return best, float(scores[best])


def classifier_orientation(image: Image.Image) -> tuple[OrientationDegrees, float]:
    """Small feature classifier over the four cardinal orientations."""
    scores = {
        degrees: _classifier_score(gray, mask)
        for degrees, gray, mask in _upright_views(image)
    }
    best = max(_ORIENTATIONS, key=lambda d: scores[d])
    return best, float(scores[best])


def upright_image(image: Image.Image, orientation: OrientationDegrees) -> Image.Image:
    """Undo a clockwise content rotation so the page is upright."""
    if orientation == 0:
        return image.copy()
    # Content was rotated CW by ``orientation``; Pillow rotates CCW.
    return image.rotate(orientation, expand=True, fillcolor=(255, 255, 255)).convert(
        "RGB"
    )


def apply_orientation(page: Page, result: OrientationResult) -> OrientationResult:
    """Apply only a clear OCR-scored orientation correction.

    On disagreement the image is left unchanged so readers can try each
    candidate in ``result.candidates_for_reading``.
    """
    if not result.agreed:
        return result

    correction = result.candidates_for_reading[0]
    if correction == 0:
        page.orientation = 0
        return result

    if not page.has_image:
        page.orientation = correction
        page.rotated = True
        return result

    corrected = upright_image(page.image, correction)
    page.bind_image(
        corrected,
        transforms=(f"orientation_degrees:{correction}", "convert_mode:RGB"),
    )
    page.width = corrected.size[0]
    page.height = corrected.size[1]
    page.orientation = 0
    page.rotated = True
    return result


def _candidates_for_reading(
    classic: OrientationDegrees,
    classifier: OrientationDegrees,
) -> tuple[OrientationDegrees, ...]:
    if classic == classifier:
        return (classic,)
    # Stable order: classic first, then classifier.
    return (classic, classifier)


def _rotate_cw(image: Image.Image, degrees: OrientationDegrees) -> Image.Image:
    if degrees == 0:
        return image.copy()
    return image.rotate(-degrees, expand=True, fillcolor=(255, 255, 255)).convert("RGB")


def _to_gray(image: Image.Image) -> NDArray[np.uint8]:
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cast(NDArray[np.uint8], gray)


def _ink_mask(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Binary ink mask (255 = ink). Empty pages yield an all-zero mask."""
    if gray.size == 0:
        return np.zeros_like(gray)
    # Invert so ink is bright for Otsu on typical white pages.
    inverted = np.subtract(255, gray, dtype=np.uint8)
    if int(inverted.max()) - int(inverted.min()) < 8:
        return np.zeros_like(gray)
    _threshold, mask = cv2.threshold(
        inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return cast(NDArray[np.uint8], mask)


def _upright_views(
    image: Image.Image,
) -> Iterator[tuple[OrientationDegrees, NDArray[np.uint8], NDArray[np.uint8]]]:
    """Grey image and ink mask as if each clockwise turn were undone.

    A quarter turn only moves pixels: the grey values, and so the Otsu
    threshold, are the same in every view.
    """
    gray = _to_gray(image)
    mask = _ink_mask(gray)
    for degrees in _ORIENTATIONS:
        # np.rot90 turns counter-clockwise, as Image.rotate in upright_image does.
        turns = degrees // 90
        yield (
            degrees,
            np.ascontiguousarray(np.rot90(gray, turns)),
            np.ascontiguousarray(np.rot90(mask, turns)),
        )


def _projection_score(mask: NDArray[np.uint8]) -> float:
    """Higher when ink forms strong horizontal bands (text lines)."""
    if mask.size == 0 or int(np.count_nonzero(mask)) < 20:
        return 0.0
    row_proj = np.count_nonzero(mask, axis=1).astype(np.float64)
    col_proj = np.count_nonzero(mask, axis=0).astype(np.float64)
    row_var = float(np.var(row_proj))
    col_var = float(np.var(col_proj))
    if row_var + col_var <= 1e-9:
        return 0.0
    # Prefer horizontal structure strongly over vertical.
    return row_var / (col_var + 1.0)


def _global_vertical_mass_score(mask: NDArray[np.uint8]) -> float:
    """Positive when ink mass sits in the upper half (titles, headers, forms).

    Distinguishes 0° from 180° (and 90° from 270°) when letter-level
    ascender/descender cues are weak — e.g. all-caps printed pages.
    """
    if mask.size == 0:
        return 0.0
    rows = np.count_nonzero(mask, axis=1)
    total = int(rows.sum())
    if total < 30:
        return 0.0
    row_sum = int(np.arange(rows.size, dtype=np.int64) @ rows.astype(np.int64))
    relative = float(np.float64(row_sum) / total) / float(max(mask.shape[0] - 1, 1))
    return 0.5 - relative


def _line_asymmetry_score(mask: NDArray[np.uint8]) -> float:
    """Positive when ink sits toward the top of text-line bands (upright Latin)."""
    if mask.size == 0:
        return 0.0
    ink = mask > 0
    if int(ink.sum()) < 30:
        return 0.0

    row_proj = ink.sum(axis=1).astype(np.float64)
    if float(row_proj.max()) <= 0.0:
        return 0.0
    threshold = 0.25 * float(row_proj.max())
    active = row_proj >= threshold
    # Segment contiguous active row bands.
    padded = np.concatenate(([False], active, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    scores: list[float] = []
    for start, end in zip(starts, ends, strict=True):
        height = int(end - start)
        if height < 4:
            continue
        band = ink[start:end, :]
        if not band.any():
            continue
        ys, _xs = np.where(band)
        # Relative to band: 0 = top, 1 = bottom. Upright text mass is slightly
        # above centre because ascenders outweigh descenders.
        relative = ys.astype(np.float64) / float(max(height - 1, 1))
        centre_bias = 0.5 - float(relative.mean())
        scores.append(centre_bias)
    if not scores:
        return 0.0
    return float(np.mean(scores))


def _classic_score(gray: NDArray[np.uint8], mask: NDArray[np.uint8]) -> float:
    del gray  # only the other detector needs it
    # Close horizontally to emphasise text lines.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 2))
    closed = cast(NDArray[np.uint8], cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel))
    structure = _projection_score(closed)
    mass = _global_vertical_mass_score(mask)
    asymmetry = _line_asymmetry_score(mask)
    # Structure picks the axis; mass/asymmetry break 0 vs 180.
    return structure * 10.0 + mass * 25.0 + asymmetry * 3.0


def _gradient_hv_ratio(gray: NDArray[np.uint8]) -> float:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    energy_x = float(np.mean(np.abs(grad_x)))
    energy_y = float(np.mean(np.abs(grad_y)))
    # Upright text has stronger vertical edges (stroke sides) relative to
    # horizontal edges along baselines — prefer moderate y/x balance with
    # horizontal runs; use energy_x / energy_y so horizontal strokes win.
    return energy_x / (energy_y + 1e-6)


def _mean_run_length(rows: NDArray[np.bool_]) -> float:
    """Mean length of ink runs of 2+ pixels along each row, all rows at once."""
    height, width = rows.shape
    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = rows
    diff = np.diff(padded, axis=1)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    lengths = lengths[lengths >= 2]
    if lengths.size == 0:
        return 0.0
    return float(np.mean(lengths))


def _run_length_score(mask: NDArray[np.uint8]) -> float:
    """Mean horizontal ink run length over vertical — higher for upright lines."""
    ink = mask > 0
    if int(ink.sum()) < 20:
        return 0.0

    horiz = _mean_run_length(ink)
    vert = _mean_run_length(ink.T)
    return horiz / (vert + 1e-6)


def _top_bottom_ink_ratio(mask: NDArray[np.uint8]) -> float:
    """Ink in the top third minus ink in the bottom third (normalised)."""
    if mask.size == 0:
        return 0.0
    h = mask.shape[0]
    if h < 9:
        return 0.0
    third = max(h // 3, 1)
    top = float(np.count_nonzero(mask[:third, :]))
    bottom = float(np.count_nonzero(mask[-third:, :]))
    total = top + bottom
    if total <= 0.0:
        return 0.0
    return (top - bottom) / total


def _classifier_score(gray: NDArray[np.uint8], mask: NDArray[np.uint8]) -> float:
    if int(np.count_nonzero(mask)) < 20:
        return 0.0
    hv = _gradient_hv_ratio(gray)
    runs = _run_length_score(mask)
    structure = _projection_score(mask)
    mass = _global_vertical_mass_score(mask)
    top_bottom = _top_bottom_ink_ratio(mask)
    # Linear "tiny classifier" over hand-crafted features (no extra deps).
    # Uses top/bottom thirds instead of line asymmetry so it is independent
    # of the classic detector's closed-projection path.
    return structure * 6.0 + runs * 2.0 + hv * 0.5 + mass * 20.0 + top_bottom * 8.0
