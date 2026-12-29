"""Which box of a printed row of choices has a mark, measured from its ink.

A vision model often returns the first choice of such a row whatever is ticked.
Here nothing is read: the row is found by its printed label, the empty squares by
their outline, and the ink inside them is compared. Everything is relative to the
size of the print, so no form's layout is assumed. When the squares cannot be
found, or it is not clear that exactly one is marked, there is no answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from torus.core.models import BBox

Gray = NDArray[np.uint8]

# In heights of one printed line.
_BEFORE = 0.7
_AFTER = 0.7
_WIDTH_PER_CHOICE = 4.5
_SMALLEST = 0.75
_LARGEST = 1.6

_OUTLINE = 0.72  # share of each side that must be drawn
_LIKE_THE_FIRST = 0.5  # enough for a square in line with, and as big as, a clear one
_MARKED = 0.08  # share of the inside covered with ink
_CLEAN = 0.03
_DARKNESS = (0.55, 0.7, 0.82)  # of the paper's brightness: dark, then paler print


@dataclass(frozen=True)
class _Square:
    score: float
    x: int
    y: int
    side: int


def marked_choice(
    image: Image.Image, label: BBox, line_height: float, choices: int
) -> tuple[int, BBox] | None:
    """Position of the only marked square after the label, and where it is.

    ``line_height`` is the usual height of a printed word, as a share of the page.
    """
    width, height = image.size
    line = line_height * height
    if choices < 2 or line < 8:
        return None
    middle = (label.y0 + label.y1) / 2 * height
    left = int(label.x1 * width + 0.1 * line)
    right = min(width, int(left + _WIDTH_PER_CHOICE * choices * line))
    top = max(0, int(middle - (0.5 + _BEFORE) * line))
    bottom = min(height, int(middle + (0.5 + _AFTER) * line))
    if right - left < 2 * line or bottom - top < line:
        return None
    gray = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
    paper = float(np.percentile(gray, 90))
    for share in _DARKNESS:
        ink = (gray < share * paper).astype(np.uint8)
        squares = _squares(ink, line)
        if len(squares) != choices:
            continue
        filled = [_inside(ink, square) for square in squares]
        marked = [i for i, amount in enumerate(filled) if amount >= _MARKED]
        if len(marked) != 1 or any(
            amount > _CLEAN for i, amount in enumerate(filled) if i != marked[0]
        ):
            return None
        square = squares[marked[0]]
        return marked[0], BBox(
            x0=(left + square.x) / width,
            y0=(top + square.y) / height,
            x1=min(1.0, (left + square.x + square.side) / width),
            y1=min(1.0, (top + square.y + square.side) / height),
        )
    return None


def _squares(ink: Gray, line: float) -> list[_Square]:
    """Equal squares in one row, from left to right."""
    length = max(5, int(0.55 * line))
    tall, wide = np.ones((length, 1), np.uint8), np.ones((1, length), np.uint8)
    upright = cast(Gray, cv2.morphologyEx(ink, cv2.MORPH_OPEN, tall))
    level = cast(Gray, cv2.morphologyEx(ink, cv2.MORPH_OPEN, wide))
    # A scan is never quite straight: a side may wander by one pixel.
    upright = cast(Gray, cv2.dilate(upright, np.ones((1, 3), np.uint8)))
    level = cast(Gray, cv2.dilate(level, np.ones((3, 1), np.uint8)))
    clear = _candidates(upright, level, line, _OUTLINE)
    if not clear:
        return []
    first = clear[0]
    slack = max(2, round(0.12 * first.side))
    alike = [
        s
        for s in _candidates(upright, level, line, _LIKE_THE_FIRST)
        if abs(s.y - first.y) <= slack and abs(s.side - first.side) <= slack
    ]
    kept: list[_Square] = []
    for square in [first, *alike]:
        if all(abs(square.x - other.x) > 1.3 * first.side for other in kept):
            kept.append(square)
    return sorted(kept, key=lambda s: s.x)


def _candidates(upright: Gray, level: Gray, line: float, share: float) -> list[_Square]:
    height, width = upright.shape
    rows = np.pad(np.cumsum(level, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    columns = np.pad(np.cumsum(upright, axis=0, dtype=np.int32), ((1, 0), (0, 0)))
    found: list[_Square] = []
    for side in range(int(_SMALLEST * line), int(_LARGEST * line) + 1):
        if side >= min(height, width):
            break
        across = (rows[:, side:] - rows[:, :-side]) / side  # (y, x)
        down = (columns[side:, :] - columns[:-side, :]) / side
        across = across[:, : width - side]
        weakest = np.minimum.reduce(
            [
                across[: height - side],
                across[side:],
                down[: height - side, : width - side],
                down[: height - side, side:],
            ]
        )
        for y, x in zip(*np.nonzero(weakest >= share), strict=True):
            found.append(_Square(float(weakest[y, x]), int(x), int(y), side))
    return sorted(found, key=lambda s: -s.score)


def _inside(ink: Gray, square: _Square) -> float:
    edge = max(2, square.side // 6) + 1
    part = ink[
        square.y + edge : square.y + square.side - edge,
        square.x + edge : square.x + square.side - edge,
    ]
    return float(part.mean()) if part.size else 0.0


def usual_line_height(words: Sequence[tuple[str, BBox]]) -> float:
    """The middle height of the printed words; one tall scribble does not matter."""
    heights = sorted(box.y1 - box.y0 for text, box in words if len(text.strip()) > 2)
    return heights[len(heights) // 2] if heights else 0.0
