"""Pydantic data models passed between pipeline stages.

These are the frozen interchange types. Stages depend on them (and the
protocols), never on each other's internals.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from torus.core.errors import EvidenceRequiredError, ImageNotLoadedError
from torus.core.types import (
    Charset,
    FieldStatus,
    OrientationDegrees,
    RegionKind,
)


class BBox(BaseModel):
    """Axis-aligned box in normalised page coordinates (0–1, top-left origin)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _ordered_and_in_unit_square(self) -> BBox:
        for name, value in (
            ("x0", self.x0),
            ("y0", self.y0),
            ("x1", self.x1),
            ("y1", self.y1),
        ):
            if not 0.0 <= value <= 1.0:
                msg = f"{name} must be in [0, 1], got {value}"
                raise ValueError(msg)
        if self.x0 >= self.x1:
            msg = f"x0 must be < x1, got {self.x0} >= {self.x1}"
            raise ValueError(msg)
        if self.y0 >= self.y1:
            msg = f"y0 must be < y1, got {self.y0} >= {self.y1}"
            raise ValueError(msg)
        return self


# Value read by transcribing a piece of the page; its box is that whole piece.
TRANSCRIPTION_METHOD = "vlm_page_transcription"
# In place of a printed label: the model worked the answer out from the page.
WORKED_OUT_LABEL = "(worked out, not written)"


# "unclear": the closer look could not settle it; "not_found": it saw no such answer.
SecondLook = Literal["same", "changed", "doubted", "unclear", "not_found"]


class FieldLocalization(BaseModel):
    """Unconfirmed model localization for one configured field on one page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field_key: str = Field(min_length=1)
    field_label: str = Field(min_length=1)
    section_id: str = Field(min_length=1, max_length=48, pattern=r"^[a-z0-9_]+$")
    page_index: int = Field(ge=0)
    label_bbox: BBox
    value_bbox: BBox
    value: str = ""
    model_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    method: str = Field(min_length=1)
    reason: str = ""
    review_status: FieldStatus = FieldStatus.NEEDS_REVIEW
    second_reader_agrees: bool | None = Field(
        default=None, description="None: the second reader did not find the value."
    )
    second_look: SecondLook | None = None

    @model_validator(mode="after")
    def _plausible_boxes(self) -> FieldLocalization:
        if self.method == TRANSCRIPTION_METHOD:
            return self
        boxes = (self.label_bbox, self.value_bbox)
        for box in boxes:
            if box.x1 - box.x0 < 0.003 or box.y1 - box.y0 < 0.003:
                msg = "localization box is too small"
                raise ValueError(msg)
            if (box.x1 - box.x0) * (box.y1 - box.y0) > 0.85:
                msg = "localization box is suspiciously large"
                raise ValueError(msg)
        intersection = max(
            0.0,
            min(self.label_bbox.x1, self.value_bbox.x1)
            - max(self.label_bbox.x0, self.value_bbox.x0),
        ) * max(
            0.0,
            min(self.label_bbox.y1, self.value_bbox.y1)
            - max(self.label_bbox.y0, self.value_bbox.y0),
        )
        smaller_area = min(
            (self.label_bbox.x1 - self.label_bbox.x0)
            * (self.label_bbox.y1 - self.label_bbox.y0),
            (self.value_bbox.x1 - self.value_bbox.x0)
            * (self.value_bbox.y1 - self.value_bbox.y0),
        )
        if smaller_area > 0.0 and intersection / smaller_area > 0.95:
            msg = "label and value boxes overlap almost entirely"
            raise ValueError(msg)
        return self


class FieldLocalizationCandidate(BaseModel):
    """Word- and layout-backed candidate shown to a local VLM selector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = Field(min_length=1)
    field_key: str = Field(min_length=1)
    field_label: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    label_bbox: BBox
    value_bbox: BBox
    value: str = ""
    word_match_method: str = Field(pattern=r"^matched_(exact|fuzzy)$")
    word_match_score: float = Field(ge=0.0, le=1.0)
    open_cv_agreement: bool


class TranscribedText(BaseModel):
    """One answer exactly as the model read it, and the page piece it came from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section: str = ""
    label: str = ""  # empty: nothing is printed beside the text
    value: str
    piece: BBox
    value_box: BBox | None = Field(
        default=None, description="The value itself, when local OCR found it."
    )
    asked_field: str | None = Field(
        default=None,
        description="The field the model gave this answer for; None = match its label.",
    )
    second_reader_agrees: bool | None = None
    model_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="The model's own probability for the value's weakest part.",
    )
    second_look: SecondLook | None = Field(
        default=None,
        description=(
            "A closer second reading: same = it read this value too; doubted = it "
            "read another one; changed = this is that other one; unclear = it could "
            "not read it. None = not looked at again."
        ),
    )


class UnmatchedText(BaseModel):
    """A reading that belongs to no column; listed so nothing read is lost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_index: int = Field(ge=0)
    section: str = ""
    label: str = ""
    value: str


class FieldLocalizationBatch(BaseModel):
    """Validated field locations returned from one local model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fields: list[FieldLocalization] = Field(default_factory=list)
    rejected_count: int = Field(default=0, ge=0)
    rejection_counts: dict[str, int] = Field(default_factory=dict)
    time_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    texts: list[TranscribedText] = Field(
        default_factory=list, description="Every answer read, matched or not."
    )
    empty: list[TranscribedText] = Field(
        default_factory=list,
        description="Labels the model saw with nothing written beside them.",
    )
    requests: int = Field(default=0, ge=0, description="Model requests made.")


class LabelAnchor(BaseModel):
    """Optional label that anchors a value region (found at run time)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str | None = None
    bbox: BBox | None = None


class Page(BaseModel):
    """One rendered page. Image pixels stay lazy until accessed."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    index: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    orientation: OrientationDegrees = 0
    page_type: str | None = None
    blank: bool = False
    low_quality: bool = False
    rotated: bool = False
    two_tone: bool = Field(
        default=False, description="Scanned in pure black and white, without greys."
    )
    scan_dpi: int | None = Field(
        default=None, gt=0, description="Resolution of the scan, when it is one image."
    )
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)

    _image: Any | None = PrivateAttr(default=None)
    _image_loader: Callable[[], Any] | None = PrivateAttr(default=None)
    _source_image_version: str = PrivateAttr(default="page_input")
    _image_revision: int = PrivateAttr(default=0)
    _image_transforms: list[str] = PrivateAttr(default_factory=list)

    def bind_image(
        self,
        image: Any,
        *,
        source_image_version: str | None = None,
        transforms: tuple[str, ...] = (),
    ) -> None:
        """Attach an already-loaded image (tests, in-memory pipelines)."""
        if source_image_version is not None:
            self._source_image_version = source_image_version
        self._image_transforms.extend(transforms)
        self._image_revision += len(transforms)
        self._image = image
        self._image_loader = None
        self._attach_image_provenance(image)

    def bind_image_loader(self, loader: Callable[[], Any]) -> None:
        """Attach a lazy loader; pixels are fetched on first ``image`` access."""
        self._image_loader = loader
        self._image = None

    @property
    def image_version(self) -> str:
        return f"{self._source_image_version}:v{self._image_revision}"

    @property
    def image_transforms(self) -> tuple[str, ...]:
        return tuple(self._image_transforms)

    @property
    def image(self) -> Any:
        if self._image is not None:
            return self._image
        if self._image_loader is not None:
            self._image = self._image_loader()
            self._attach_image_provenance(self._image)
            return self._image
        raise ImageNotLoadedError(
            f"page {self.index} has no image or image loader bound"
        )

    def _attach_image_provenance(self, image: Any) -> None:
        info = getattr(image, "info", None)
        if isinstance(info, dict):
            info["_torus_image_version"] = self.image_version
            info["_torus_image_transforms"] = self.image_transforms

    @property
    def has_image(self) -> bool:
        return self._image is not None or self._image_loader is not None


class Document(BaseModel):
    """A source file split into pages."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    id: str = Field(min_length=1, description="Content hash of the source file.")
    source_path: str
    pages: list[Page] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class Region(BaseModel):
    """A located region on a page, ready to be read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    bbox: BBox
    kind: RegionKind
    label_anchor: LabelAnchor | None = None


class Reading(BaseModel):
    """One reader's output for one region.

    Soft failures set ``error`` and leave ``text`` empty; the pipeline continues.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    region_id: str = Field(min_length=1)
    reader_name: str = Field(min_length=1)
    reader_version: str = Field(min_length=1)
    text: str = ""
    char_confidences: list[float] | None = None
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    time_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None

    @field_validator("char_confidences")
    @classmethod
    def _char_confidences_in_unit_interval(
        cls, value: list[float] | None
    ) -> list[float] | None:
        if value is None:
            return value
        for score in value:
            if not 0.0 <= score <= 1.0:
                msg = f"char confidence must be in [0, 1], got {score}"
                raise ValueError(msg)
        return value


class Candidate(BaseModel):
    """Voted value for a region after consensus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    region_id: str = Field(min_length=1)
    text: str
    agreeing_readers: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class Evidence(BaseModel):
    """Source region for a mapped field value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    bbox: BBox
    pdf_label: str | None = None
    localization_method: str | None = None
    section_id: str | None = None


class ValidationResult(BaseModel):
    """Outcome of one validator on one value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    validator_name: str = Field(min_length=1)
    passed: bool
    message: str | None = None

    @property
    def proven(self) -> bool:
        """Passed in full; a pass with a note was only partly checked."""
        return self.passed and self.message is None


class ValidationContext(BaseModel):
    """Context available to validators (other fields, lookups, page types)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_key: str = Field(min_length=1)
    row_values: Mapping[str, str | None] = Field(default_factory=dict)
    document_id: str | None = None
    page_types: tuple[str, ...] = ()
    extras: Mapping[str, str] = Field(default_factory=dict)


class FieldValue(BaseModel):
    """One Excel column value for one output row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_key: str = Field(min_length=1)
    value: str | None = None
    status: FieldStatus
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    validator_results: list[ValidationResult] = Field(default_factory=list)
    reason: str | None = None

    @model_validator(mode="after")
    def _value_requires_evidence(self) -> FieldValue:
        if self.value is not None and self.value != "" and not self.evidence:
            raise EvidenceRequiredError(
                f"field {self.column_key!r} has a value but no evidence regions"
            )
        return self


class ReaderCaps(BaseModel):
    """What a reader can handle; used for routing and doctor checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scripts: list[str] = Field(default_factory=list)
    handwriting: bool = False
    printed: bool = True
    layout: bool = False
    per_char_confidence: bool = False


class ReadHint(BaseModel):
    """Decoding constraints taken from the field spec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    charset: Charset = Charset.ANY
    script: str | None = None
    language: str | None = None
    expected_length: int | None = Field(default=None, ge=0)
    min_length: int | None = Field(default=None, ge=0)
    max_length: int | None = Field(default=None, ge=0)


class PageTypePrediction(BaseModel):
    """Classifier output for one page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_type: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    alternatives: list[tuple[str, float]] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Final pipeline output for one document against one template."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    document_id: str = Field(min_length=1)
    template_id: str = Field(min_length=1)
    rows: list[dict[str, FieldValue]] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model_versions: dict[str, str] = Field(default_factory=dict)
    config_hash: str = Field(min_length=1)
    unmatched: list[UnmatchedText] = Field(default_factory=list)
    unread_pages: list[int] = Field(
        default_factory=list,
        description="Pages (0-based) with a part that could not be read.",
    )
