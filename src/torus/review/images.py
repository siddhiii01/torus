"""Crop and page-in-context PNGs for the review UI (P9.1).

Boxes are normalised (0–1, top-left origin), so nothing here knows a page size
or a layout. Input images are PIL images (what ``torus.ingest`` produces).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

from torus.core.crop import CropSpec
from torus.core.models import BBox

_MAX_CROP_SIDE = 900
_MAX_PAGE_SIDE = 1600
_HIGHLIGHT = (255, 0, 0)
_OTHER = (255, 160, 0)


def _to_png(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _fit(image: Any, max_side: int) -> Any:
    from PIL import Image

    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def crop_png(image: Any, box: BBox, *, pad: float = 0.01) -> bytes:
    """PNG of ``box`` with ``pad`` (fraction of page) of context on each side."""
    spec = CropSpec.from_image(
        image,
        box,
        padding_fraction=pad,
        output_mode="RGB",
        max_side=_MAX_CROP_SIDE,
    )
    return _to_png(spec.crop(image))


def page_png(
    image: Any,
    highlight: BBox,
    *,
    others: Sequence[BBox] = (),
) -> bytes:
    """Whole page, downscaled, with ``highlight`` boxed in red.

    ``others`` (other evidence of the same field) are boxed in orange.
    """
    from PIL import ImageDraw

    scaled = _fit(image.convert("RGB"), _MAX_PAGE_SIDE)
    draw = ImageDraw.Draw(scaled)
    for box in others:
        draw.rectangle(
            CropSpec.from_bbox(
                image_size=(scaled.width, scaled.height), bbox=box
            ).pixel_box,
            outline=_OTHER,
            width=2,
        )
    draw.rectangle(
        CropSpec.from_bbox(
            image_size=(scaled.width, scaled.height), bbox=highlight
        ).pixel_box,
        outline=_HIGHLIGHT,
        width=3,
    )
    return _to_png(scaled)
