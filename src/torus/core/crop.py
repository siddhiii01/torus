"""Coordinate contract for converting normalized boxes into image crops."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from torus.core.models import BBox

_IMAGE_VERSION_KEY = "_torus_image_version"
_IMAGE_TRANSFORMS_KEY = "_torus_image_transforms"


@dataclass(frozen=True)
class CropSpec:
    """Resolved crop geometry and the provenance of its source image."""

    source_image_version: str
    source_transforms: tuple[str, ...]
    source_size: tuple[int, int]
    bbox: BBox
    pixel_box: tuple[int, int, int, int]
    transforms: tuple[str, ...]
    output_mode: str | None = None
    max_side: int | None = None

    @property
    def crop_size(self) -> tuple[int, int]:
        left, top, right, bottom = self.pixel_box
        return right - left, bottom - top

    @classmethod
    def from_bbox(
        cls,
        *,
        image_size: tuple[int, int],
        bbox: BBox,
        source_image_version: str = "provided_image",
        source_transforms: tuple[str, ...] = (),
        padding_fraction: float = 0.0,
        output_mode: str | None = None,
        max_side: int | None = None,
    ) -> CropSpec:
        width, height = int(image_size[0]), int(image_size[1])
        if width <= 0 or height <= 0:
            raise ValueError("source image dimensions must be positive")
        if not source_image_version:
            raise ValueError("source_image_version must not be empty")
        if not math.isfinite(padding_fraction) or padding_fraction < 0:
            raise ValueError("padding_fraction must be finite and non-negative")
        if max_side is not None and max_side <= 0:
            raise ValueError("max_side must be positive")

        padded_bbox = BBox(
            x0=max(0.0, bbox.x0 - padding_fraction),
            y0=max(0.0, bbox.y0 - padding_fraction),
            x1=min(1.0, bbox.x1 + padding_fraction),
            y1=min(1.0, bbox.y1 + padding_fraction),
        )
        x0 = max(
            0,
            min(width, math.floor(math.nextafter(padded_bbox.x0 * width, math.inf))),
        )
        y0 = max(
            0,
            min(height, math.floor(math.nextafter(padded_bbox.y0 * height, math.inf))),
        )
        x1 = max(
            x0 + 1,
            min(width, math.ceil(math.nextafter(padded_bbox.x1 * width, -math.inf))),
        )
        y1 = max(
            y0 + 1,
            min(height, math.ceil(math.nextafter(padded_bbox.y1 * height, -math.inf))),
        )

        transforms: list[str] = []
        if padding_fraction:
            transforms.append(f"pad_fraction:{padding_fraction:g}")
        transforms.extend(
            ("normalized_bbox_to_pixel_floor_ceil", "clamp_to_source", "crop")
        )
        if output_mode is not None:
            transforms.append(f"convert_mode:{output_mode}")
        if max_side is not None and max(x1 - x0, y1 - y0) > max_side:
            transforms.append(f"resize_lanczos_max_side:{max_side}")
        return cls(
            source_image_version=source_image_version,
            source_transforms=source_transforms,
            source_size=(width, height),
            bbox=padded_bbox,
            pixel_box=(x0, y0, x1, y1),
            transforms=tuple(transforms),
            output_mode=output_mode,
            max_side=max_side,
        )

    @classmethod
    def from_image(
        cls,
        image: Any,
        bbox: BBox,
        *,
        padding_fraction: float = 0.0,
        output_mode: str | None = None,
        max_side: int | None = None,
    ) -> CropSpec:
        size = getattr(image, "size", None)
        if size is None:
            raise TypeError("crop source must expose an image size")
        info = getattr(image, "info", None)
        info = info if isinstance(info, dict) else {}
        version = info.get(_IMAGE_VERSION_KEY)
        raw_transforms = info.get(_IMAGE_TRANSFORMS_KEY, ())
        source_transforms = (
            tuple(item for item in raw_transforms if isinstance(item, str))
            if isinstance(raw_transforms, (tuple, list))
            else ()
        )
        return cls.from_bbox(
            image_size=(int(size[0]), int(size[1])),
            bbox=bbox,
            source_image_version=(
                version if isinstance(version, str) else "provided_image"
            ),
            source_transforms=source_transforms,
            padding_fraction=padding_fraction,
            output_mode=output_mode,
            max_side=max_side,
        )

    @classmethod
    def from_gemma_box_2d(
        cls,
        box_2d: Sequence[int | float],
        *,
        image_size: tuple[int, int],
        source_image_version: str,
        source_transforms: tuple[str, ...] = (),
    ) -> CropSpec:
        if len(box_2d) != 4:
            raise ValueError("Gemma box_2d must contain four coordinates")
        y0, x0, y1, x1 = (float(value) for value in box_2d)
        if not all(math.isfinite(value) for value in (y0, x0, y1, x1)):
            raise ValueError("Gemma box_2d coordinates must be finite")
        y0, x0, y1, x1 = (
            max(0.0, min(1000.0, value)) / 1000.0 for value in (y0, x0, y1, x1)
        )
        bbox = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
        return cls.from_bbox(
            image_size=image_size,
            bbox=bbox,
            source_image_version=source_image_version,
            source_transforms=source_transforms,
        )

    def to_gemma_box_2d(self) -> list[int]:
        return [
            round(self.bbox.y0 * 1000),
            round(self.bbox.x0 * 1000),
            round(self.bbox.y1 * 1000),
            round(self.bbox.x1 * 1000),
        ]

    def map_local_bbox_to_source(self, bbox: BBox) -> BBox:
        """Map a normalized box on the crop back to its source image."""
        left, top, right, bottom = self.pixel_box
        crop_width, crop_height = right - left, bottom - top
        source_width, source_height = self.source_size
        return BBox(
            x0=max(0.0, min(1.0, (left + bbox.x0 * crop_width) / source_width)),
            y0=max(0.0, min(1.0, (top + bbox.y0 * crop_height) / source_height)),
            x1=max(0.0, min(1.0, (left + bbox.x1 * crop_width) / source_width)),
            y1=max(0.0, min(1.0, (top + bbox.y1 * crop_height) / source_height)),
        )

    def crop(self, image: Any) -> Any:
        size = getattr(image, "size", None)
        crop = getattr(image, "crop", None)
        if size is None or not callable(crop):
            raise TypeError("crop source must expose size and crop()")
        if (int(size[0]), int(size[1])) != self.source_size:
            raise ValueError("crop source dimensions do not match CropSpec")

        result = crop(self.pixel_box)
        if self.output_mode is not None:
            convert = getattr(result, "convert", None)
            if not callable(convert):
                raise TypeError("crop source does not support mode conversion")
            result = convert(self.output_mode)
        if self.max_side is not None and max(result.size) > self.max_side:
            from PIL import Image

            scale = self.max_side / max(result.size)
            resized = (
                max(1, round(result.width * scale)),
                max(1, round(result.height * scale)),
            )
            result = result.resize(resized, Image.Resampling.LANCZOS)

        info = getattr(result, "info", None)
        if isinstance(info, dict):
            info[_IMAGE_VERSION_KEY] = f"{self.source_image_version}:crop"
            info[_IMAGE_TRANSFORMS_KEY] = (
                *self.source_transforms,
                *self.transforms,
            )
        return result
