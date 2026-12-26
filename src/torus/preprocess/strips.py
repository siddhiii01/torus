"""Cut a page into full-width strips, between lines of text where possible.

A cut across the page never separates a label from the answer beside it. Each
strip starts a row or two above the end of the one before, so a row damaged by a
cut is whole in the other strip, and its section heading can be carried over.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from torus.core.models import BBox

_WORK_WIDTH = 1200
_INK_BELOW = 150
_CLEAR_INK = 0.004  # specks: at most this share of a row is dark
_MIN_GAP_PX = 4
_SEARCH = 0.08  # how far a cut may move, as a share of the page height


def strip_boxes(page: Image.Image, count: int, overlap: float) -> list[BBox]:
    """``count`` overlapping strips, top to bottom (page fractions)."""
    if count < 2:
        return [BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)]
    ink = _row_ink(page)
    height = len(ink)
    repeat = max(1.0, overlap * height / count)
    starts: list[int] = [0]
    ends: list[int] = []
    for number in range(1, count):
        end, clear = _best_row(ink, height * number / count, _SEARCH * height)
        # With no gap the cut damages a row: repeat more of the page.
        wanted = end - repeat * (1.0 if clear else 2.0)
        start, _ = _best_row(ink, wanted, repeat / 2)
        ends.append(end)
        starts.append(max(starts[-1] + 1, min(start, end - 1)))
    ends.append(height)
    return [
        BBox(x0=0.0, y0=start / height, x1=1.0, y1=end / height)
        for start, end in zip(starts, ends, strict=True)
    ]


def _row_ink(page: Image.Image) -> NDArray[np.float64]:
    """Share of dark pixels in each row, without table walls and specks."""
    scale = min(1.0, _WORK_WIDTH / max(1, page.width))
    size = (max(1, round(page.width * scale)), max(1, round(page.height * scale)))
    grey = np.asarray(page.convert("L").resize(size, Image.Resampling.BOX))
    dark = (grey < _INK_BELOW).astype(np.uint8)
    # A table's side walls cross every gap between its rows.
    tall = np.ones((max(3, size[1] // 28), 1), np.uint8)
    walls = cv2.morphologyEx(dark, cv2.MORPH_OPEN, tall)
    text = cv2.subtract(dark, cv2.dilate(walls, np.ones((1, 5), np.uint8)))
    text = cv2.medianBlur(text, 3)
    share: NDArray[np.float64] = text.astype(np.float64).mean(axis=1)
    return share


def _best_row(
    ink: NDArray[np.float64], target: float, reach: float
) -> tuple[int, bool]:
    """The middle of the nearest clear gap, else the emptiest nearby row."""
    low = max(1, int(target - reach))
    high = min(len(ink) - 1, int(target + reach) + 1)
    if low >= high:
        return min(max(1, int(target)), len(ink) - 1), False
    middles: list[float] = []
    start: int | None = None
    for row in range(low, high + 1):
        is_clear = row < high and float(ink[row]) <= _CLEAR_INK
        if is_clear and start is None:
            start = row
        elif start is not None and not is_clear:
            if row - start >= _MIN_GAP_PX:
                # In a tall gap, the point closest to where the cut was wanted.
                edge = _MIN_GAP_PX / 2
                middles.append(min(max(target, start + edge), row - edge))
            start = None
    if middles:
        nearest: float = min(middles, key=lambda middle: abs(middle - target))
        return round(nearest), True
    window = np.convolve(ink, np.ones(5) / 5, mode="same")[low:high]
    return low + int(np.argmin(window)), False
