"""Remove character-box ("comb") rulings from a page, keeping the handwriting.

Forms print one small box per character. Readers take the box walls for ``1``,
``I`` or ``L``. A comb is recognised by what only a comb has: thin walls at one
constant pitch, standing on a thin baseline. Words, tables and check boxes do
not repeat at such a pitch, so they are left alone.

A wall or baseline is erased pixel row by pixel row, and kept wherever ink runs
through it, because that is a pen stroke crossing the ruling.
"""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from torus.config.schemas import CombLinesConfig

U8 = NDArray[np.uint8]
Bools = NDArray[np.bool_]
Ints = NDArray[np.int64]


class CombLinesResult(BaseModel):
    """What was removed (counts only, never content)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    combs: int = Field(default=0, ge=0)
    walls: int = Field(default=0, ge=0)


def remove_comb_lines(
    image: Image.Image, config: CombLinesConfig | None = None
) -> tuple[Image.Image, CombLinesResult]:
    """Return a copy without comb rulings, plus how many were found."""
    cfg = config if config is not None else CombLinesConfig()
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    gray = cast(U8, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    ink = gray < cfg.ink_threshold
    width = ink.shape[1]
    pitch_range = (width * cfg.min_pitch_ratio, width * cfg.max_pitch_ratio)
    if pitch_range[0] < 8:  # too small to tell a wall from a letter
        return image.convert("RGB"), CombLinesResult()

    baselines = _baselines(ink, min_length=int(3 * pitch_range[0]))
    found: list[tuple[Ints, Ints, list[int], int, float]] = []
    leftover: list[tuple[Ints, Ints]] = []
    for xs, ys in baselines:
        comb = _find_walls(ink, xs, ys, pitch_range, cfg)
        if comb is None:
            leftover.append((xs, ys))
        else:
            found.append((xs, ys, *comb))
    if found and cfg.min_group_cells < cfg.min_cells:
        # Dates are often printed as groups of two boxes. That is too short to
        # recognise alone, but not when it repeats the pitch of the page's combs.
        pitch = float(np.median([comb[4] for comb in found]))
        near = (max(pitch_range[0], pitch * 0.92), min(pitch_range[1], pitch * 1.08))
        short = cfg.model_copy(
            update={"min_cells": cfg.min_group_cells, "min_wall_share": 1.0}
        )
        for xs, ys in leftover:
            if len(xs) <= (cfg.min_cells + 1) * pitch:
                comb = _find_walls(ink, xs, ys, near, short, pitch_range[0])
                if comb is not None:
                    found.append((xs, ys, *comb))
    if not found:
        return image.convert("RGB"), CombLinesResult()

    erase = np.zeros_like(ink)
    for xs, ys, centres, height, _pitch in found:
        limit = max(3, round(pitch_range[0] * 0.3))
        thickness = _wall_thickness(ink, centres, xs, ys, height, limit)
        for x in centres:
            _erase_wall(ink, erase, x, int(ys[x - xs[0]]), height, thickness)
        first = max(int(xs[0]), centres[0] - thickness)
        last = min(int(xs[-1]), centres[-1] + thickness)
        for x in range(first, last + 1):
            _erase_baseline(ink, erase, x, int(ys[x - xs[0]]), limit)
    combs, walls = len(found), sum(len(comb[2]) for comb in found)
    _erase_slivers(ink, erase)
    _reconnect_strokes(ink, erase, cfg.reconnect_px)
    # Also clear the grey edge of each line, but not the edge of kept strokes.
    grown = cv2.dilate(erase.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    kept = cv2.dilate((ink & ~erase).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    clear = erase | (grown & ~kept)
    rgb[clear] = 255
    return Image.fromarray(rgb), CombLinesResult(combs=combs, walls=walls)


def _baselines(ink: Bools, *, min_length: int) -> list[tuple[Ints, Ints]]:
    """Thin, long, nearly level lines as (every x, y at that x)."""
    # Joining one row up and down keeps a slightly tilted line in one piece.
    thick = cv2.dilate(ink.astype(np.uint8), np.ones((3, 5), np.uint8))
    lines = cv2.morphologyEx(
        thick, cv2.MORPH_OPEN, np.ones((1, min_length), dtype=np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
    found: list[tuple[Ints, Ints]] = []
    for index in range(1, count):
        x, y, w, h = (int(v) for v in stats[index][:4])
        mask = labels[y : y + h, x : x + w] == index
        depth = mask.sum(axis=0)
        if float(np.median(depth)) > max(8.0, min_length * 0.2):
            continue  # a solid bar, not a ruling
        bottoms = h - 1 - np.argmax(mask[::-1], axis=0)
        ys = y + bottoms - (np.median(depth) / 2)
        # Letters touching the line bend it locally; a median ignores them.
        smooth = _running_median(ys, max(5, min_length // 2))
        found.append(
            (np.arange(x, x + w, dtype=np.int64), np.round(smooth).astype(np.int64))
        )
    return found


def _running_median(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return cast(NDArray[np.float64], np.median(view, axis=1))


def _find_walls(
    ink: Bools,
    xs: Ints,
    ys: Ints,
    pitch_range: tuple[float, float],
    cfg: CombLinesConfig,
    height_pitch: float | None = None,
) -> tuple[list[int], int, float] | None:
    """Wall centres at one constant pitch, wall height, pitch; None = no comb."""
    height = round((height_pitch or pitch_range[0]) * cfg.wall_height_to_min_pitch)
    if ys.min() - height < 0:
        return None
    # A ruling is unbroken ink; the bottoms of printed letters are not.
    on_line = ink[np.clip(ys[None, :] + np.arange(-2, 3)[:, None], 0, len(ink) - 1), xs]
    if float(on_line.any(axis=0).mean()) < cfg.min_baseline_ink:
        return None
    # Share of the wall height that is ink, for each x along the baseline.
    rows = ys[None, :] - np.arange(2, height)[:, None]
    column = ink[rows, xs[None, :]]
    fill = column.mean(axis=0)
    # A wall may lean by a pixel or two over its height.
    lean = np.maximum.reduce([np.roll(fill, s) for s in (-1, 0, 1)])
    length = len(xs)
    best: tuple[float, float, float] | None = None
    for pitch in np.arange(pitch_range[0], pitch_range[1], 0.25):
        if length < cfg.min_cells * pitch * 0.9:
            break
        for phase in np.arange(0.0, pitch, 2.0):
            at = np.round(np.arange(phase, length - 0.51, pitch)).astype(int)
            if len(at) < cfg.min_cells + 1:
                continue
            hits = lean[at] >= cfg.wall_fill_min
            score = float(hits.mean())
            # Between walls there must be far less full-height ink, otherwise
            # this is dense text or a solid area.
            middle = np.round(at[:-1] + pitch / 2).astype(int)
            contrast = score - float((lean[middle] >= cfg.wall_fill_min).mean())
            if score >= cfg.min_wall_share and contrast >= 0.4:
                rank = score + 0.2 * contrast
                if best is None or rank > best[0]:
                    best = (rank, float(pitch), float(phase))
    if best is None:
        return None
    _, pitch, phase = best
    reach = max(2, round(pitch * 0.09))
    centres: list[int] = []
    for ideal in np.arange(phase, length - 0.51, pitch):
        low = max(0, round(ideal) - reach)
        window = fill[low : round(ideal) + reach + 1]
        if len(window) and float(window.max()) >= cfg.wall_fill_min * 0.8:
            peak = np.flatnonzero(window >= window.max() - 0.05)
            centres.append(int(xs[0]) + low + int(round(float(peak.mean()))))
    return (centres, height, pitch) if len(centres) > cfg.min_cells - 1 else None


def _erase_slivers(ink: Bools, erase: Bools) -> None:
    """Drop hair-thin leftovers beside erased rulings; pen dots are thicker."""
    rest = (ink & ~erase).astype(np.uint8)
    near = cv2.dilate(erase.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    radius = cv2.distanceTransform(rest, cv2.DIST_L2, 3)
    count, labels = cv2.connectedComponents(rest)
    thickest = np.zeros(count)
    np.maximum.at(thickest, labels.ravel().astype(np.int64), radius.ravel())
    touches = np.zeros(count, dtype=bool)
    touches[np.unique(labels[near])] = True
    drop = touches & (thickest <= 2.0)
    drop[0] = False
    erase |= drop[labels]


def _reconnect_strokes(ink: Bools, erase: Bools, size: int) -> None:
    """Give back erased ink that bridges two nearby parts of a pen stroke."""
    if size < 2:
        return
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    kept = (ink & ~erase).astype(np.uint8)
    erase &= ~((cv2.morphologyEx(kept, cv2.MORPH_CLOSE, kernel) > 0) & ink)


def _wall_thickness(
    ink: Bools, centres: list[int], xs: Ints, ys: Ints, height: int, limit: int
) -> int:
    """Median ink width across the walls, so letters beside them are not shaved."""
    widths: list[int] = []
    for x in centres:
        y = int(ys[x - xs[0]])
        for row in range(y - height + 1, y - 4):
            if not ink[row, x]:
                continue
            left = right = x
            while left > 0 and ink[row, left - 1] and x - left <= limit:
                left -= 1
            while right + 1 < ink.shape[1] and ink[row, right + 1]:
                right += 1
                if right - x > limit:
                    break
            if right - left < limit:
                widths.append(right - left + 1)
    return min(limit, int(np.median(widths)) + 1) if widths else limit


def _erase_wall(
    ink: Bools, erase: Bools, x: int, y: int, height: int, thickness: int
) -> None:
    """Erase one wall upwards from the baseline until it ends."""
    width = ink.shape[1]
    half = max(1, thickness // 2)
    top = max(0, y - round(height * 1.5))
    misses = 0
    for row in range(y, top - 1, -1):
        window = ink[row, max(0, x - half) : min(width, x + half + 1)]
        if not window.any():
            misses += 1
            if misses > 2:
                return
            continue
        misses = 0
        left = x - half
        right = x + half
        beyond_left = left - 1 >= 0 and bool(ink[row, left - 1])
        beyond_right = right + 1 < width and bool(ink[row, right + 1])
        if beyond_left and beyond_right:
            continue  # a stroke crosses the wall here
        erase[row, max(0, left) : min(width, right + 1)] |= window


def _erase_baseline(ink: Bools, erase: Bools, x: int, y: int, thickness: int) -> None:
    """Erase the baseline at one x unless a stroke passes down through it."""
    half = max(1, thickness // 2)
    low, high = max(0, y - half), min(ink.shape[0], y + half + 1)
    above = low - 1 >= 0 and bool(ink[low - 1, x])
    below = high < ink.shape[0] and bool(ink[high, x])
    if not (above and below):
        erase[low:high, x] |= ink[low:high, x]
