"""Build word- and OpenCV-backed localization candidates."""

from __future__ import annotations

from collections.abc import Sequence

from torus.config.schemas import FieldSpec, LabelAnchorConfig
from torus.core.models import FieldLocalizationCandidate, Region
from torus.layout.geometry import bbox_iou
from torus.layout.relative import RelativePlacement, find_value_candidates_by_placement
from torus.layout.word_matching import WordLabelMatch, words_within_box
from torus.readers.classic.common import OcrWord

_OPENCV_SOURCES = frozenset({"classic", "comb", "checkbox", "table", "stamp"})


def build_localization_candidates(
    matches: Sequence[WordLabelMatch],
    words: Sequence[OcrWord],
    fields: Sequence[FieldSpec],
    regions: Sequence[Region],
    *,
    page_index: int,
    config: LabelAnchorConfig,
    layout_sources: Sequence[str],
    label_region_iou_min: float,
) -> list[FieldLocalizationCandidate]:
    """Create candidate value boxes only where OCR and OpenCV layout overlap."""
    field_by_key = {field.key: field for field in fields}
    label_kinds = frozenset(config.label_kinds)
    opencv_available = bool(_OPENCV_SOURCES.intersection(layout_sources))
    result: list[FieldLocalizationCandidate] = []
    per_field_counts: dict[str, int] = {}

    for match in matches:
        field = field_by_key.get(match.field_key)
        if field is None or not opencv_available:
            continue
        matching_labels = [
            region
            for region in regions
            if region.kind.value in label_kinds
            and bbox_iou(region.bbox, match.bbox) >= label_region_iou_min
        ]
        if not matching_labels:
            continue
        matching_labels.sort(
            key=lambda region: (-bbox_iou(region.bbox, match.bbox), region.id)
        )
        label_region = matching_labels[0]
        value_regions = find_value_candidates_by_placement(
            match.bbox,
            regions,
            config=config,
            exclude_ids=frozenset({label_region.id}),
        )
        seen_boxes: set[tuple[float, float, float, float]] = set()
        for placement in config.prefer:
            region = value_regions.get(RelativePlacement(placement))
            if region is None:
                continue
            box_key = (
                region.bbox.x0,
                region.bbox.y0,
                region.bbox.x1,
                region.bbox.y1,
            )
            if box_key in seen_boxes:
                continue
            seen_boxes.add(box_key)
            occurrence = per_field_counts.get(field.key, 0)
            candidate_id = f"p{page_index}:{field.key}:{occurrence}"
            per_field_counts[field.key] = occurrence + 1
            value = " ".join(words_within_box(words, region.bbox))
            result.append(
                FieldLocalizationCandidate(
                    candidate_id=candidate_id,
                    field_key=field.key,
                    field_label=match.label_text,
                    page_index=page_index,
                    label_bbox=match.bbox,
                    value_bbox=region.bbox,
                    value=value,
                    word_match_method=match.method,
                    word_match_score=match.score,
                    open_cv_agreement=True,
                )
            )

    return result
