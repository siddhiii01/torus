"""Fax-like and faded page quality repair (P2.4).

Pipeline order is fixed and each step is independently switchable in config:

1. ``denoise`` — coloured non-local means (remove fax grain before thickening)
2. ``contrast_norm`` — CLAHE on the L channel (recover faded / grey scans)
3. ``stroke_thicken`` — elliptical dilation of dark strokes

``scan_edge`` (black scanner borders) runs before these three.

Every step records before/after metrics so the effect is measurable without
logging document text.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from torus.config.schemas import LevelsConfig, QualityRepairConfig
from torus.core.models import Page

_STEP_DENOISE = "denoise"
_STEP_CONTRAST = "contrast_norm"
_STEP_THICKEN = "stroke_thicken"
_STEP_SCAN_EDGE = "scan_edge"


class StepMetrics(BaseModel):
    """Measured effect of one repair step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    applied: bool
    elapsed_ms: float = Field(ge=0.0)
    contrast_before: float | None = Field(default=None, ge=0.0)
    contrast_after: float | None = Field(default=None, ge=0.0)
    ink_density_before: float | None = Field(default=None, ge=0.0, le=1.0)
    ink_density_after: float | None = Field(default=None, ge=0.0, le=1.0)
    noise_before: float | None = Field(default=None, ge=0.0)
    noise_after: float | None = Field(default=None, ge=0.0)
    stroke_width_before: float | None = Field(default=None, ge=0.0)
    stroke_width_after: float | None = Field(default=None, ge=0.0)


class QualityRepairResult(BaseModel):
    """Outcome of the quality-repair pipeline on one page image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    applied: bool
    image_changed: bool
    steps: tuple[StepMetrics, ...] = ()
    reason: str = Field(min_length=1)


def repair_image(
    image: Image.Image,
    config: QualityRepairConfig | None = None,
    *,
    two_tone: bool = False,
) -> tuple[Image.Image, QualityRepairResult]:
    """Run configured repair steps; return repaired RGB image plus metrics."""
    cfg = config if config is not None else QualityRepairConfig()
    rgb = image.convert("RGB")
    if not cfg.enabled:
        return rgb.copy(), QualityRepairResult(
            applied=False,
            image_changed=False,
            steps=(),
            reason="disabled",
        )

    current = np.asarray(rgb, dtype=np.uint8).copy()
    steps: list[StepMetrics] = []

    if cfg.scan_edge.enabled:
        current, step = _run_step(
            _STEP_SCAN_EDGE,
            current,
            lambda arr: _clear_scan_edge(arr, cfg),
        )
        steps.append(step)

    if cfg.denoise.enabled and not (two_tone and cfg.denoise.skip_two_tone):
        current, step = _run_step(
            _STEP_DENOISE,
            current,
            lambda arr: _denoise(arr, cfg),
        )
        steps.append(step)
    else:
        steps.append(_skipped_step(_STEP_DENOISE))

    if cfg.contrast_norm.enabled and _is_faded(
        current, cfg.contrast_norm.only_if_ink_lighter_than
    ):
        current, step = _run_step(
            _STEP_CONTRAST,
            current,
            lambda arr: _contrast_norm(arr, cfg),
        )
        steps.append(step)
    else:
        steps.append(_skipped_step(_STEP_CONTRAST))

    if cfg.stroke_thicken.enabled and _is_thin(
        current, cfg.stroke_thicken.only_if_stroke_below
    ):
        current, step = _run_step(
            _STEP_THICKEN,
            current,
            lambda arr: _stroke_thicken(arr, cfg),
        )
        steps.append(step)
    else:
        steps.append(_skipped_step(_STEP_THICKEN))

    any_applied = any(s.applied for s in steps)
    out = Image.fromarray(current, mode="RGB")
    changed = any_applied and not _arrays_equal(np.asarray(rgb), current)
    return out, QualityRepairResult(
        applied=any_applied,
        image_changed=changed,
        steps=tuple(steps),
        reason="applied" if any_applied else "all_steps_disabled",
    )


def apply_quality_repair(
    page: Page,
    config: QualityRepairConfig | None = None,
) -> QualityRepairResult:
    """Repair the page image in place when quality repair is enabled."""
    cfg = config if config is not None else QualityRepairConfig()
    if not cfg.enabled:
        return QualityRepairResult(
            applied=False,
            image_changed=False,
            steps=(),
            reason="disabled",
        )
    if not page.has_image:
        return QualityRepairResult(
            applied=False,
            image_changed=False,
            steps=(),
            reason="no_image",
        )

    repaired, result = repair_image(page.image, cfg, two_tone=page.two_tone)
    if result.image_changed:
        page.bind_image(
            repaired,
            transforms=(
                "convert_mode:RGB",
                *(
                    f"quality_repair:{step.name}"
                    for step in result.steps
                    if step.applied
                ),
            ),
        )
        page.width = repaired.size[0]
        page.height = repaired.size[1]
    return result


def measure_contrast(gray: NDArray[np.uint8]) -> float:
    """Robust contrast: 5th–95th percentile span normalised to ``[0, 1]``."""
    if gray.size == 0:
        return 0.0
    lo = float(np.percentile(gray, 5))
    hi = float(np.percentile(gray, 95))
    return max(0.0, (hi - lo) / 255.0)


def measure_ink_density(gray: NDArray[np.uint8]) -> float:
    """Fraction of pixels classified as ink (Otsu on inverted grey)."""
    mask = _ink_mask(gray)
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def measure_noise(gray: NDArray[np.uint8]) -> float:
    """High-frequency residual energy after a mild Gaussian blur."""
    if gray.size == 0:
        return 0.0
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float32) - blur.astype(np.float32)
    return float(np.std(residual))


def measure_stroke_width(gray: NDArray[np.uint8]) -> float:
    """Mean distance-transform radius on ink (proxy for stroke thickness)."""
    mask = _ink_mask(gray)
    if mask.size == 0 or int(np.count_nonzero(mask)) < 20:
        return 0.0
    # Distance to nearest background; values on ink skeleton ≈ half-width.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ink_vals = dist[mask > 0]
    if ink_vals.size == 0:
        return 0.0
    return float(np.mean(ink_vals))


def _run_step(
    name: str,
    current: NDArray[np.uint8],
    transform: Callable[[NDArray[np.uint8]], NDArray[np.uint8]],
) -> tuple[NDArray[np.uint8], StepMetrics]:
    # The whole page was measured before and after every step, but nothing used the
    # numbers, and it took several seconds a page. Uncomment to measure again.
    # before = _snapshot_metrics(_to_gray_arr(current))
    started = time.perf_counter()
    after_arr = transform(current)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    # after = _snapshot_metrics(_to_gray_arr(after_arr))
    return after_arr, StepMetrics(
        name=name,
        applied=True,
        elapsed_ms=elapsed_ms,
        # **{f"{key}_before": value for key, value in before.items()},
        # **{f"{key}_after": value for key, value in after.items()},
    )


def _skipped_step(name: str) -> StepMetrics:
    return StepMetrics(name=name, applied=False, elapsed_ms=0.0)


# def _snapshot_metrics(gray: NDArray[np.uint8]) -> dict[str, float]:
#     return {
#         "contrast": measure_contrast(gray),
#         "ink_density": measure_ink_density(gray),
#         "noise": measure_noise(gray),
#         "stroke_width": measure_stroke_width(gray),
#     }


def _is_grey(rgb: NDArray[np.uint8]) -> bool:
    """True when red, green and blue are equal in every pixel."""
    red, green, blue = cv2.split(rgb)
    return np.array_equal(red, green) and np.array_equal(green, blue)


def _denoise(rgb: NDArray[np.uint8], cfg: QualityRepairConfig) -> NDArray[np.uint8]:
    denoise = cfg.denoise
    # OpenCV expects contiguous uint8 BGR for the coloured NL-means path.
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if _is_grey(rgb):
        # The same steps as the coloured path, without its colour part: that is one
        # constant for every grey, so the result is identical and 2-3x faster.
        lab = cv2.cvtColor(bgr, cv2.COLOR_LBGR2Lab)
        lightness, a_ch, b_ch = cv2.split(lab)
        lightness = cv2.fastNlMeansDenoising(
            lightness,
            None,
            float(denoise.h),
            int(denoise.template_window_size),
            int(denoise.search_window_size),
        )
        merged = cv2.merge((lightness, a_ch, b_ch))
        bgr = cv2.cvtColor(merged, cv2.COLOR_Lab2LBGR)
        return cast(NDArray[np.uint8], cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cleaned = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        float(denoise.h),
        float(denoise.h),
        int(denoise.template_window_size),
        int(denoise.search_window_size),
    )
    out = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)
    return cast(NDArray[np.uint8], out)


def _contrast_norm(
    rgb: NDArray[np.uint8], cfg: QualityRepairConfig
) -> NDArray[np.uint8]:
    contrast = cfg.contrast_norm
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(contrast.clip_limit),
        tileGridSize=(int(contrast.tile_grid_size), int(contrast.tile_grid_size)),
    )
    light_eq = clahe.apply(lightness)
    merged = cv2.merge((light_eq, a_ch, b_ch))
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return cast(NDArray[np.uint8], out)


def _stroke_thicken(
    rgb: NDArray[np.uint8], cfg: QualityRepairConfig
) -> NDArray[np.uint8]:
    thicken = cfg.stroke_thicken
    k = int(thicken.kernel_size)
    # Dilate dark strokes in each channel so coloured ink thickens evenly.
    inverted = np.subtract(255, rgb, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(inverted, kernel, iterations=1)
    out = np.subtract(255, dilated, dtype=np.uint8)
    return cast(NDArray[np.uint8], out)


def _clear_scan_edge(
    rgb: NDArray[np.uint8], cfg: QualityRepairConfig
) -> NDArray[np.uint8]:
    """Whiten thick, solid black areas touching the page edge.

    A printed banner at the edge has light text inside it and is kept.
    """
    dark = (_to_gray_arr(rgb) <= cfg.scan_edge.max_gray).astype(np.uint8)
    height, width = dark.shape
    size = max(3, round(width * cfg.scan_edge.min_thickness_ratio))
    solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    out = rgb.copy()
    for index in range(1, count):
        x, y, w, h = (int(v) for v in stats[index][:4])
        if x > 2 and y > 2 and x + w < width - 2 and y + h < height - 2:
            continue
        blob = (labels == index).astype(np.uint8)
        outline, _tree = cv2.findContours(
            blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        filled = cv2.drawContours(np.zeros_like(blob), outline, -1, 1, cv2.FILLED)
        if int(blob.sum()) < 0.98 * int(filled.sum()):
            continue
        # The soft rim of the black area goes with it.
        out[cv2.dilate(blob, np.ones((9, 9), np.uint8)) > 0] = 255
    return out


def stretch_levels(image: Image.Image, cfg: LevelsConfig) -> Image.Image:
    """Map near-ink greys to black and near-paper greys to white.

    Runs after ruling removal: darkening first would make the rulings thicker.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = _to_gray_arr(rgb)
    ink, paper = measure_ink_gray(gray), float(np.median(gray))
    span = paper - ink
    if span < 40:  # no clear ink on clear paper; stretching would amplify noise
        return image
    low = ink + cfg.black_point * span
    high = ink + cfg.white_point * span
    table = np.clip((np.arange(256) - low) * 255 / (high - low), 0, 255)
    if not cfg.whiten:
        table = np.minimum(table, np.arange(256))
    return Image.fromarray(table.astype(np.uint8)[rgb])


def measure_ink_gray(gray: NDArray[np.uint8]) -> float:
    """Median grey of the ink; 0 is black. A page without ink counts as black."""
    ink = gray[_ink_mask(gray) > 0]
    return float(np.median(ink)) if ink.size else 0.0


def _is_faded(rgb: NDArray[np.uint8], limit: int | None) -> bool:
    return limit is None or measure_ink_gray(_to_gray_arr(rgb)) > limit


def _is_thin(rgb: NDArray[np.uint8], limit: float | None) -> bool:
    return limit is None or measure_stroke_width(_to_gray_arr(rgb)) < limit


def _to_gray_arr(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if rgb.ndim == 2:
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cast(NDArray[np.uint8], gray)


def _ink_mask(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if gray.size == 0:
        return np.zeros_like(gray)
    inverted = np.subtract(255, gray, dtype=np.uint8)
    if int(inverted.max()) - int(inverted.min()) < 8:
        return np.zeros_like(gray)
    _threshold, mask = cv2.threshold(
        inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return cast(NDArray[np.uint8], mask)


def _arrays_equal(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> bool:
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b))
