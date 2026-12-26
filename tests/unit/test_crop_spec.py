from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from torus.core.crop import CropSpec
from torus.core.models import BBox
from torus.readers.crop_hash import crop_image, pixel_box
from torus.review.images import crop_png


def _iou(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> float:
    ix0, iy0 = max(left[0], right[0]), max(left[1], right[1])
    ix1, iy1 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def test_fractional_bbox_edges_are_covered_outward() -> None:
    bbox = BBox(x0=0.101, y0=0.201, x1=0.119, y1=0.219)

    actual = pixel_box((100, 100), bbox)

    assert actual == (10, 20, 12, 22)


def test_review_and_reader_crops_share_pixel_contract() -> None:
    bbox = BBox(x0=0.101, y0=0.201, x1=0.119, y1=0.219)
    image = Image.new("RGB", (100, 100), "white")

    png = crop_png(image, bbox, pad=0)
    with Image.open(BytesIO(png)) as review_crop:
        assert review_crop.size == (2, 2)


@pytest.mark.parametrize("dpi", [72, 150, 300, 600])
def test_pdf_scale_preserves_fractional_known_rectangle(dpi: int) -> None:
    width = round(8.5 * dpi)
    height = round(11 * dpi)
    x0, y0 = width // 3, height // 4
    x1, y1 = x0 + max(8, width // 20), y0 + max(8, height // 20)
    bbox = BBox(
        x0=(x0 + 0.2) / width,
        y0=(y0 + 0.2) / height,
        x1=(x1 - 0.2) / width,
        y1=(y1 - 0.2) / height,
    )

    actual = pixel_box((width, height), bbox)

    assert _iou(actual, (x0, y0, x1, y1)) >= 0.95


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_rotated_page_boxes_remain_in_page_coordinates(degrees: int) -> None:
    width, height = 240, 160
    x0, y0, x1, y1 = 20, 30, 180, 110
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).rectangle((x0, y0, x1 - 1, y1 - 1), fill="red")
    rotated = image.rotate(-degrees, expand=True)
    if degrees == 0:
        expected = (x0, y0, x1, y1)
    elif degrees == 90:
        expected = (height - y1, x0, height - y0, x1)
    elif degrees == 180:
        expected = (width - x1, height - y1, width - x0, height - y0)
    else:
        expected = (y0, width - x1, y1, width - x0)
    bbox = BBox(
        x0=expected[0] / rotated.width,
        y0=expected[1] / rotated.height,
        x1=expected[2] / rotated.width,
        y1=expected[3] / rotated.height,
    )

    actual = pixel_box(rotated.size, bbox)
    cropped = crop_image(rotated, bbox)

    assert _iou(actual, expected) >= 0.95
    assert cropped.size == (expected[2] - expected[0], expected[3] - expected[1])


def test_skewed_synthetic_region_crop_has_expected_bounds() -> None:
    image = Image.new("RGB", (300, 200), "white")
    polygon = [(80, 50), (180, 58), (170, 118), (70, 110)]
    ImageDraw.Draw(image).polygon(polygon, fill="blue")
    expected = (70, 50, 181, 119)
    bbox = BBox(
        x0=expected[0] / image.width,
        y0=expected[1] / image.height,
        x1=expected[2] / image.width,
        y1=expected[3] / image.height,
    )

    cropped = crop_image(image, bbox)
    actual = pixel_box(image.size, bbox)

    assert _iou(actual, expected) >= 0.95
    assert cropped.size == (expected[2] - expected[0], expected[3] - expected[1])


def test_page_edge_box_is_clamped_and_at_least_one_pixel() -> None:
    bbox = BBox(x0=0.999, y0=0.999, x1=1.0, y1=1.0)

    actual = pixel_box((100, 80), bbox)

    assert actual == (99, 79, 100, 80)


def test_crop_does_not_change_aspect_ratio() -> None:
    image = Image.new("RGB", (300, 200), "white")
    bbox = BBox(x0=0.1, y0=0.2, x1=0.4, y1=0.8)
    expected_box = pixel_box(image.size, bbox)

    cropped = crop_image(image, bbox)

    assert cropped.size == (
        expected_box[2] - expected_box[0],
        expected_box[3] - expected_box[1],
    )
    assert cropped.width / cropped.height == pytest.approx(
        (expected_box[2] - expected_box[0]) / (expected_box[3] - expected_box[1])
    )


def test_review_crop_resize_preserves_aspect_ratio_and_records_steps() -> None:
    image = Image.new("RGB", (2000, 1000), "white")
    spec = CropSpec.from_image(
        image,
        BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
        output_mode="RGB",
        max_side=900,
    )

    cropped = spec.crop(image)

    assert cropped.size == (900, 450)
    assert "convert_mode:RGB" in spec.transforms
    assert "resize_lanczos_max_side:900" in spec.transforms


def test_training_crop_uses_shared_fractional_boundary_contract() -> None:
    from torus.learn.dataset import crop_box as training_crop

    image = Image.new("RGB", (100, 100), "white")
    bbox = BBox(x0=0.101, y0=0.201, x1=0.119, y1=0.219)

    assert training_crop(image, bbox).size == (2, 2)


def test_gemma_box_2d_round_trips_with_provenance() -> None:
    spec = CropSpec.from_gemma_box_2d(
        [100, 200, 600, 800],
        image_size=(1000, 500),
        source_image_version="synthetic_rotated_page",
        source_transforms=("rotate_90", "deskew_2deg"),
    )

    assert spec.bbox == BBox(x0=0.2, y0=0.1, x1=0.8, y1=0.6)
    assert spec.pixel_box == (200, 50, 800, 300)
    assert spec.to_gemma_box_2d() == [100, 200, 600, 800]
    assert spec.source_image_version == "synthetic_rotated_page"
    assert spec.source_transforms == ("rotate_90", "deskew_2deg")


def test_gemma_box_2d_clamps_to_image_edges() -> None:
    spec = CropSpec.from_gemma_box_2d(
        [-10, -5, 1010, 1005],
        image_size=(100, 80),
        source_image_version="synthetic_page",
    )

    assert spec.bbox == BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
    assert spec.pixel_box == (0, 0, 100, 80)


def test_gemma_crop_box_maps_back_to_source_page() -> None:
    page_crop = CropSpec.from_bbox(
        image_size=(1000, 500),
        bbox=BBox(x0=0.2, y0=0.1, x1=0.8, y1=0.6),
        source_image_version="synthetic_page",
    )
    gemma_crop_box = CropSpec.from_gemma_box_2d(
        [100, 200, 600, 800],
        image_size=page_crop.crop_size,
        source_image_version="synthetic_page_crop",
    )

    mapped = page_crop.map_local_bbox_to_source(gemma_crop_box.bbox)

    assert mapped == BBox(x0=0.32, y0=0.15, x1=0.68, y1=0.4)


def test_crop_spec_captures_page_image_transform_history() -> None:
    from torus.core.models import Page

    image = Image.new("RGB", (100, 80), "white")
    page = Page(index=0, width=100, height=80)
    page.bind_image(image, source_image_version="pdf_render_300dpi")
    page.bind_image(
        image.copy(),
        transforms=("orientation_degrees:90", "deskew_angle_degrees:2.0"),
    )

    spec = CropSpec.from_image(page.image, BBox(x0=0.1, y0=0.1, x1=0.5, y1=0.5))

    assert spec.source_image_version == "pdf_render_300dpi:v2"
    assert spec.source_transforms == (
        "orientation_degrees:90",
        "deskew_angle_degrees:2.0",
    )
    cropped = spec.crop(page.image)
    assert cropped.info["_torus_image_version"] == "pdf_render_300dpi:v2:crop"
    assert cropped.info["_torus_image_transforms"][-3:] == (
        "normalized_bbox_to_pixel_floor_ceil",
        "clamp_to_source",
        "crop",
    )
