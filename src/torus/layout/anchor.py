"""Label anchoring: read labels → match field specs → locate value regions (P4.2)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from torus.config.schemas import FieldSpec, FormFamilySpec, LabelAnchorConfig
from torus.core.models import BBox, FieldLocalization, LabelAnchor, Reading, Region
from torus.core.protocols import Reader
from torus.core.types import RegionKind
from torus.layout.embed import LabelEmbedder
from torus.layout.family import anchor_config_for_field, label_center_bonus
from torus.layout.match import LabelFieldMatch, LabelMatchKind, match_label_to_fields
from torus.layout.relative import (
    RelativePlacement,
    find_value_candidates_by_placement,
    find_value_near_label,
)


class SideValueCandidate(BaseModel):
    """Closest detected value region for one label-relative placement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    placement: RelativePlacement
    region: Region


class AnchoredField(BaseModel):
    """A template field located via its printed label and a nearby value region."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_key: str = Field(min_length=1)
    match: LabelFieldMatch | None = None
    label_region: Region
    value_region: Region
    placement: RelativePlacement
    side_candidates: list[SideValueCandidate] = Field(default_factory=list)
    localization_method: str = "label_anchor"
    localization: FieldLocalization | None = None


def anchored_from_localization(
    localization: FieldLocalization,
    *,
    occurrence_index: int = 0,
) -> AnchoredField:
    """Adapt a validated model location to the existing crop-reading path."""
    label_anchor = LabelAnchor(
        text=localization.field_label,
        bbox=localization.label_bbox,
    )
    prefix = (
        f"localizer:{localization.page_index}:{localization.field_key}:"
        f"{occurrence_index}"
    )
    label_region = Region(
        id=f"{prefix}:label",
        page_index=localization.page_index,
        bbox=localization.label_bbox,
        kind=RegionKind.TEXT_LINE,
        label_anchor=label_anchor,
    )
    value_region = Region(
        id=f"{prefix}:value",
        page_index=localization.page_index,
        bbox=localization.value_bbox,
        kind=RegionKind.FIELD_VALUE,
        label_anchor=label_anchor,
    )
    return AnchoredField(
        field_key=localization.field_key,
        match=None,
        label_region=label_region,
        value_region=value_region,
        placement=RelativePlacement.SAME_ROW,
        localization_method=localization.method,
        localization=localization,
    )


def read_region_texts(
    image: object,
    regions: Sequence[Region],
    reader: Reader,
    *,
    hint: object | None = None,
) -> dict[str, str]:
    """Run a printed-text reader on each region; soft-skip failures.

    ``hint`` is forwarded when it is a ``ReadHint``; otherwise the reader
    receives a default empty hint via ``Reading`` path — callers that have a
    real ``ReadHint`` should pass it.
    """
    from torus.core.models import ReadHint

    rh = hint if isinstance(hint, ReadHint) else ReadHint()
    out: dict[str, str] = {}
    for region in regions:
        try:
            reading: Reading = reader.read(image, region, rh)
        except Exception:  # noqa: BLE001 — reader hard fail → skip region
            continue
        if reading.error or not reading.text.strip():
            continue
        out[region.id] = reading.text.strip()
    return out


def anchor_fields(
    regions: Sequence[Region],
    fields: Sequence[FieldSpec],
    label_texts: Mapping[str, str],
    *,
    config: LabelAnchorConfig | None = None,
    embedder: LabelEmbedder | None = None,
    family_hint: FormFamilySpec | None = None,
    family_match_tolerance: float = 0.08,
    on_label_match: Callable[[Region, LabelFieldMatch | None], None] | None = None,
) -> list[AnchoredField]:
    """Match labelled regions to field specs and attach nearby value regions.

    ``label_texts`` maps region id → printed OCR text (from a real reader or a
    mock). Positions come only from ``regions``; nothing is hard-coded.

    ``family_hint`` is optional (P4.7): it may reorder relative placement search
    and break ties toward stored label centres. Anchoring must succeed without it.
    """
    cfg = config if config is not None else LabelAnchorConfig()
    if not cfg.enabled:
        return []

    label_kinds = frozenset(cfg.label_kinds)
    # Only non-passthrough / non-duplicate columns are anchored.
    target_fields = [f for f in fields if not f.passthrough and f.duplicate_of is None]
    if not target_fields:
        return []

    # Score every label-kind region that has text.
    candidates: list[tuple[Region, LabelFieldMatch]] = []
    for region in regions:
        if region.kind.value not in label_kinds:
            continue
        text = label_texts.get(region.id)
        if text is None or not text.strip():
            continue
        hit = match_label_to_fields(
            text,
            target_fields,
            embedder=embedder,
            embedding_min=cfg.embedding_min,
        )
        if on_label_match is not None:
            on_label_match(region, hit)
        if hit is None:
            continue
        candidates.append((region, hit))

    # Greedy: match kind, then score, then optional family centre proximity.
    candidates.sort(
        key=lambda item: (
            0 if item[1].kind is LabelMatchKind.EXACT else 1,
            0 if item[1].kind is LabelMatchKind.SYNONYM else 1,
            -item[1].score,
            -label_center_bonus(
                family_hint,
                item[1].field_key,
                item[0].bbox,
                match_tolerance=family_match_tolerance,
            ),
        )
    )

    used_labels: set[str] = set()
    recognized_label_ids = {region.id for region, _ in candidates}
    anchored: list[AnchoredField] = []

    for label_region, match in candidates:
        # A field can appear more than once on a page (for example, in
        # separate address blocks). Consume label/value regions, not field
        # keys, so each physical occurrence can be read independently.
        if label_region.id in used_labels:
            continue
        exclude = frozenset(used_labels | recognized_label_ids)
        field_cfg = anchor_config_for_field(cfg, family_hint, match.field_key)
        side_regions = find_value_candidates_by_placement(
            label_region.bbox,
            regions,
            config=field_cfg,
            exclude_ids=exclude,
        )
        found = find_value_near_label(
            label_region.bbox,
            regions,
            config=field_cfg,
            exclude_ids=exclude,
        )
        if found is None:
            found = _fallback_value_crop(
                label_region,
                regions,
                label_texts,
                boundary_ids=recognized_label_ids,
                config=field_cfg,
            )
        if found is None:
            continue
        value_region, placement = found
        # Avoid claiming another region's box that is itself a matched label.
        if value_region.id in used_labels:
            continue
        if value_region.id == label_region.id:
            continue

        value = Region(
            id=f"anchored:{match.field_key}:{label_region.page_index}",
            page_index=label_region.page_index,
            bbox=value_region.bbox,
            kind=RegionKind.FIELD_VALUE,
            label_anchor=LabelAnchor(text=match.label_text, bbox=label_region.bbox),
        )
        anchored.append(
            AnchoredField(
                field_key=match.field_key,
                match=match,
                label_region=label_region,
                value_region=value,
                placement=placement,
                side_candidates=[
                    SideValueCandidate(placement=side, region=side_region)
                    for side, side_region in side_regions.items()
                ],
            )
        )
        used_labels.add(label_region.id)
        used_labels.add(value_region.id)

    return anchored


def _fallback_value_crop(
    label: Region,
    regions: Sequence[Region],
    label_texts: Mapping[str, str],
    *,
    boundary_ids: set[str],
    config: LabelAnchorConfig,
) -> tuple[Region, RelativePlacement] | None:
    """Create a label-relative crop when layout detection missed the value.

    Recognized neighboring labels bound the crop, so the fallback does not
    borrow another field's value area. Geometry comes from this page at run
    time; no document-specific coordinates are used.
    """
    box = label.bbox
    width = box.x1 - box.x0
    height = box.y1 - box.y0
    if width <= 0.0 or height <= 0.0:
        return None

    recognized = [
        region
        for region in regions
        if region.id != label.id
        and region.id in boundary_ids
        and region.kind.value in config.label_kinds
    ]

    for name in config.prefer:
        placement = RelativePlacement(name)
        if placement in (RelativePlacement.RIGHT, RelativePlacement.SAME_ROW):
            y0 = max(0.0, box.y0 - height)
            y1 = min(1.0, box.y1 + height)
            x0 = box.x1
            x1 = min(1.0, box.x1 + config.max_right_gap)
            blockers = [
                other
                for other in recognized
                if other.bbox.x0 > box.x1
                and _vertical_overlap(y0, y1, other.bbox.y0, other.bbox.y1)
            ]
            if blockers:
                x1 = min(x1, min(other.bbox.x0 for other in blockers))
        elif placement is RelativePlacement.BELOW:
            x0 = max(0.0, box.x0 - width)
            x1 = min(1.0, box.x1 + config.max_right_gap)
            y0 = box.y1
            y1 = min(1.0, box.y1 + config.max_below_gap)
            blockers = [
                other
                for other in recognized
                if other.bbox.y0 > box.y1
                and _horizontal_overlap(x0, x1, other.bbox.x0, other.bbox.x1)
            ]
            if blockers:
                y1 = min(y1, min(other.bbox.y0 for other in blockers))
        else:
            continue

        if x1 - x0 < 0.015 or y1 - y0 < 0.008:
            continue
        generated = Region(
            id=f"fallback:{label.id}:{placement.value}",
            page_index=label.page_index,
            bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
            kind=RegionKind.FIELD_VALUE,
            label_anchor=LabelAnchor(text=label_texts[label.id], bbox=box),
        )
        return generated, placement
    return None


def _vertical_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) > max(a0, b0)


def _horizontal_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) > max(a0, b0)
