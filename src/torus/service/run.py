"""End-to-end run (P8.6): files → pages → fields → rows → Excel.

This is glue. Each stage is called through its public function; no stage's
internals are used, and the heavy parts (readers, LLM) are injected so the run
degrades instead of crashing: no reader means every column is ``not_found``, no
calibrator means nothing can be ``confirmed``, no LLM means judgement columns go
to review.

Logs carry metadata only (counts, timings, status codes), never document content
or file identifiers.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock
from typing import Any, Protocol, runtime_checkable

from torus.classify.apply import classify_page
from torus.classify.factory import build_page_classifier
from torus.classify.persons import assign_persons
from torus.config.schemas import (
    FieldSpec,
    LayoutConfig,
    PreprocessConfig,
    ReaderSpec,
    TemplateConfig,
    TorusConfig,
    VisionLocalizationConfig,
)
from torus.consensus.agreement import check_agreement
from torus.consensus.calibrate import Calibrator, extract_features, reader_fingerprint
from torus.consensus.escalate import escalate
from torus.consensus.status import assign_status
from torus.consensus.vote import VoteResult, vote
from torus.core.errors import IngestError, ReaderError
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    ExtractionResult,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
    FieldValue,
    Page,
    PageTypePrediction,
    ReadHint,
    Reading,
    Region,
    TranscribedText,
    ValidationContext,
    ValidationResult,
)
from torus.core.protocols import PageClassifier
from torus.core.types import FieldStatus, FieldType, RegionKind
from torus.ingest.formats import SUPPORTED_SUFFIXES
from torus.ingest.loader import ingest
from torus.layout.anchor import AnchoredField, anchor_fields, anchored_from_localization
from torus.layout.detect import LayoutResult, detect_layout
from torus.layout.embed import LabelEmbedder
from torus.layout.geometry import bbox_iou
from torus.layout.hybrid import build_localization_candidates
from torus.layout.match import LabelFieldMatch
from torus.layout.relative import RelativePlacement
from torus.layout.word_matching import (
    match_label_words,
    normalize_label,
    words_in_box,
    words_within_box,
)
from torus.logging import get_logger
from torus.mapping.llm_client import JsonLlmClient, build_default_llm_client
from torus.mapping.rows import FieldObservation, PageOwner
from torus.output.label_matches import (
    LabelMatchRecord,
    OcrBoxRecord,
    ValueCandidateRecord,
    write_label_matches,
)
from torus.output.live import LiveSheet
from torus.output.page_images import PageImages, WordFinder
from torus.preprocess import (
    apply_blank_detect,
    apply_orientation,
    apply_page_quality,
    apply_quality_repair,
    correct_geometry,
    detect_orientation,
    looks_empty,
)
from torus.readers.classic.common import OcrWord, build_reading
from torus.readers.general_vlm.second_look import FAILED, Question, SecondAnswer
from torus.readers.general_vlm.transcription import (
    OFF_ROUTE,
    locate_off_route,
    locate_texts,
)
from torus.readers.runner import ReaderRunner
from torus.readers.timeout import run_with_timeout
from torus.service.diagnostics import StageFunnel
from torus.service.outcomes import page_summary
from torus.service.placing import place_texts
from torus.service.readings import (
    SavedPage,
    SavedReadings,
    build_result,
    observe_saved,
    off_route_fields,
)
from torus.service.second_look import look_twice
from torus.service.ticks import measure_ticks
from torus.validate.registry import run_validators

log = get_logger(__name__)

UNCALIBRATED = "uncalibrated"
_WORD_READER = "tesseract_words"
CALIBRATOR_STALE = "calibrator_stale"


class RegionReaders(Protocol):
    """What the run needs from the reader framework (``ReaderRunner`` adapter)."""

    def names(self) -> list[str]: ...

    def family(self, name: str) -> str: ...

    def version(self, name: str) -> str: ...

    def prints_text(self, name: str) -> bool: ...

    def read(
        self, name: str, image: object, region: Region, hint: ReadHint | None
    ) -> Reading: ...

    def read_words(
        self, name: str, image: object, region: Region, hint: ReadHint
    ) -> list[OcrWord] | None: ...


@runtime_checkable
class FieldLocalizer(Protocol):
    """Optional reader capability for visual field localization."""

    def localize_fields(
        self,
        name: str,
        image: object,
        candidates: Sequence[FieldLocalizationCandidate],
        *,
        page_index: int,
        config_hash: str,
        padding_fraction: float,
    ) -> FieldLocalizationBatch | None: ...


class RunnerReaders:
    """``RegionReaders`` over the configured reader registry (skip, never crash)."""

    def __init__(
        self,
        runner: ReaderRunner,
        vision: VisionLocalizationConfig | None = None,
        cleanup: PreprocessConfig | None = None,
    ) -> None:
        self._vision = vision
        self._cleanup = cleanup
        self._runner = runner

    def names(self) -> list[str]:
        return self._runner.registry.available_names()

    def _spec(self, name: str) -> ReaderSpec:
        spec = self._runner.registry.config.get(name)
        if spec is None:
            raise KeyError(name)
        return spec

    def family(self, name: str) -> str:
        return self._spec(name).family

    def version(self, name: str) -> str:
        return self._spec(name).version or "0"

    def prints_text(self, name: str) -> bool:
        return self._spec(name).capabilities.printed

    def read(
        self,
        name: str,
        image: object,
        region: Region,
        hint: ReadHint | None = None,
    ) -> Reading:
        return self._runner.read(name, image, region, hint)

    def read_words(
        self, name: str, image: object, region: Region, hint: ReadHint
    ) -> list[OcrWord] | None:
        """Call an optional classic OCR word-box capability under the reader timeout."""
        reader = self._runner.registry.get(name)
        read_words = getattr(reader, "read_words", None)
        if not callable(read_words):
            return None
        try:
            result = run_with_timeout(
                lambda: read_words(image, region, hint),
                timeout_s=self._runner.timeout_s,
            )
        except TimeoutError as exc:
            raise ReaderError(
                f"word OCR exceeded reader timeout ({self._runner.timeout_s:.1f}s)"
            ) from exc
        if not isinstance(result, list) or any(
            not isinstance(word, OcrWord) for word in result
        ):
            raise ReaderError("word OCR returned an invalid result")
        return result

    def localize_fields(
        self,
        name: str,
        image: object,
        candidates: Sequence[FieldLocalizationCandidate],
        *,
        page_index: int,
        config_hash: str,
        padding_fraction: float,
    ) -> FieldLocalizationBatch | None:
        """Ask an optional local VLM to select from precomputed candidates."""
        reader = self._runner.registry.get(name)
        localize = getattr(reader, "localize_fields", None)
        if not callable(localize):
            return None
        timeout_s = getattr(
            reader,
            "localization_timeout_s",
            self._runner.timeout_s,
        )
        if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            timeout_s = self._runner.timeout_s
        timeout_s = max(float(timeout_s), self._runner.timeout_s)
        request_started = time.perf_counter()
        try:
            result = run_with_timeout(
                lambda: localize(
                    image,
                    candidates,
                    page_index=page_index,
                    config_hash=config_hash,
                    padding_fraction=padding_fraction,
                ),
                timeout_s=timeout_s,
            )
            if result is None:
                return None
            if not isinstance(result, FieldLocalizationBatch):
                raise ReaderError(
                    "local field localization returned an invalid response"
                )
            return result
        except TimeoutError as exc:
            log.info(
                "gemma_localization_request",
                page_number=page_index + 1,
                duration_ms=round((time.perf_counter() - request_started) * 1000.0, 1),
                configured_timeout_s=timeout_s,
                status_code=None,
                exception_category=type(exc).__name__,
                model_id=getattr(reader, "model_id", None),
                image_included=True,
                parse_outcome="request_error",
            )
            raise ReaderError(
                f"local field localization exceeded reader timeout ({timeout_s:.1f}s)"
            ) from exc

    def look_again(
        self,
        image: object,
        questions: Sequence[Question],
        *,
        page_index: int,
        progress: Callable[[str], None] | None = None,
        on_image: Callable[[str, BBox, Any], None] | None = None,
    ) -> list[SecondAnswer]:
        """Ask the page reader once more about single answers."""
        failed = [SecondAnswer(FAILED) for _ in questions]
        vision = self._vision
        if vision is None:
            return failed
        reader = self._runner.registry.get(vision.reader_name)
        look = getattr(reader, "look_again", None)
        if not callable(look):
            return failed
        per_request = getattr(reader, "localization_timeout_s", self._runner.timeout_s)
        try:
            answers = run_with_timeout(
                lambda: look(
                    image,
                    questions,
                    vision,
                    page_index=page_index,
                    cleanup=self._cleanup,
                    progress=progress,
                    on_image=on_image,
                ),
                timeout_s=max(1, len(questions)) * float(per_request),
            )
        except (TimeoutError, ReaderError) as exc:
            if progress is not None:
                progress(f"second look FAILED ({type(exc).__name__})")
            return failed
        return list(answers)

    def localize_page_fields(
        self,
        name: str,
        image: object,
        fields: Sequence[FieldSpec],
        *,
        page_index: int,
        config_hash: str,
        on_batch: Callable[[FieldLocalizationBatch], None] | None = None,
        progress: Callable[[str], None] | None = None,
        on_image: Callable[[str, BBox, Any], None] | None = None,
        poor_image: bool = False,
    ) -> FieldLocalizationBatch | None:
        """Ask an optional local VLM to propose boxes from the page itself."""
        reader = self._runner.registry.get(name)
        vision = self._vision
        transcribe = (
            getattr(reader, "transcribe_page_fields", None)
            if vision is not None and vision.mode in ("transcribe", "ask")
            else None
        )
        localize = getattr(reader, "localize_page_fields", None)
        if localize is None and transcribe is None:
            return None
        # A reader that splits the page into several requests reports the
        # budget for all of them; otherwise one request's budget applies.
        page_budget = getattr(reader, "page_localization_timeout_s", None)
        timeout_s = (
            page_budget(len(fields))
            if callable(page_budget)
            else getattr(reader, "localization_timeout_s", self._runner.timeout_s)
        )
        if transcribe is not None and vision is not None:
            # A failed piece is read again as two halves: up to three requests.
            timeout_s = (
                3
                * vision.tile_rows
                * vision.tile_cols
                * (2 if poor_image and vision.reread_poor_pages else 1)
                * getattr(reader, "localization_timeout_s", self._runner.timeout_s)
            )
        if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            timeout_s = self._runner.timeout_s
        timeout_s = max(float(timeout_s), self._runner.timeout_s)
        request_started = time.perf_counter()
        try:
            # Only readers that report batches get the callback.
            extra: dict[str, object] = {}
            if on_batch is not None:
                extra["on_batch"] = on_batch
            if progress is not None:
                extra["progress"] = progress
            if transcribe is not None:
                if on_image is not None:
                    extra["on_image"] = on_image
                if poor_image and vision is not None and vision.reread_poor_pages:
                    extra["reread"] = True

                def request() -> object:
                    return transcribe(
                        image,
                        fields,
                        vision,
                        page_index=page_index,
                        cleanup=self._cleanup,
                        **extra,
                    )
            else:
                assert localize is not None

                def request() -> object:
                    return localize(
                        image,
                        fields,
                        page_index=page_index,
                        config_hash=config_hash,
                        **extra,
                    )

            result = run_with_timeout(request, timeout_s=timeout_s)
            if result is None:
                return None
            if not isinstance(result, FieldLocalizationBatch):
                raise ReaderError(
                    "local page localization returned an invalid response"
                )
            return result
        except TimeoutError as exc:
            log.info(
                "gemma_localization_request",
                page_number=page_index + 1,
                duration_ms=round((time.perf_counter() - request_started) * 1000.0, 1),
                configured_timeout_s=timeout_s,
                status_code=None,
                exception_category=type(exc).__name__,
                model_id=getattr(reader, "model_id", None),
                image_included=True,
                parse_outcome="request_error",
            )
            raise ReaderError(
                f"local page localization exceeded reader timeout ({timeout_s:.1f}s)"
            ) from exc


@dataclass
class RunContext:
    """Everything a run needs, built once and shared across files."""

    config: TorusConfig
    template: TemplateConfig
    readers: RegionReaders
    classifier: PageClassifier | None = None
    llm_client: JsonLlmClient | None = None
    calibrator: Calibrator | None = None
    label_embedder: LabelEmbedder | None = None
    # Optional progress workbook rewritten as values arrive.
    live: LiveSheet | None = None
    # One debug log per input name, replaced each run; a batch service must not.
    overwrite_debug: bool = False
    # Receives everything read in a file, to save beside its workbook.
    on_readings: Callable[[SavedReadings], None] | None = None
    # Receives the pages read so far after each page, so a stopped run can go on.
    on_progress: Callable[[SavedReadings], None] | None = None
    # Pages from a stopped run of the same file; they are not sent again.
    resume: SavedReadings | None = None
    # Read only these pages (from 0) again; ``resume`` must hold all the others.
    only_pages: frozenset[int] | None = None
    # Receives the readings and the result, to report what happened to each column.
    on_result: Callable[[SavedReadings, ExtractionResult], None] | None = None
    # End after reading: everything read goes to ``on_readings``, no column is filled.
    stop_after_reading: bool = False
    # Words with positions from a reader on this machine: exact places and a
    # second reading for transcribed values.
    find_words: WordFinder | None = None
    # The same, only to find the place of an answer for its second look.
    find_places: WordFinder | None = None
    # Saves the images sent to the model, only when asked for.
    images: PageImages | None = None


@dataclass(frozen=True)
class RunReport:
    """Counts only — never any cell content."""

    results: list[ExtractionResult]
    files_ok: int
    files_failed: int
    failed_files: list[str]
    funnel: StageFunnel = dataclass_field(default_factory=StageFunnel)


@dataclass
class _PageWork:
    """What one page gave, until it is taken over in page order."""

    observations: list[FieldObservation] = dataclass_field(default_factory=list)
    reasons: dict[tuple[str, str], str] = dataclass_field(default_factory=dict)
    saved: dict[int, SavedPage] = dataclass_field(default_factory=dict)
    also_types: list[str] = dataclass_field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0


def collect_inputs(source: Path) -> list[Path]:
    """One file, or every supported file directly inside a folder (sorted)."""
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
    raise IngestError(f"input not found: {source.name}")


def _embedded_texts(embedded: Sequence[object]) -> dict[int, str]:
    out: dict[int, str] = {}
    for page in embedded:
        words = getattr(page, "words", ())
        if getattr(page, "usable", False) and words:
            out[page.page_index] = " ".join(w.text for w in words)  # type: ignore[attr-defined]
    return out


def _page_cleaner(config: TorusConfig) -> Callable[[Page], None]:
    pre = config.pipeline.preprocess
    orientation_vocabulary = tuple(
        cue for page_type in config.page_types.page_types for cue in page_type.text_cues
    )

    def clean(page: Page) -> None:
        if not page.has_image:
            return
        apply_orientation(
            page,
            detect_orientation(
                page.image,
                pre.orientation,
                vocabulary=orientation_vocabulary,
            ),
        )
        correct_geometry(page, pre)
        apply_quality_repair(page, pre.quality_repair)
        apply_page_quality(page, pre.page_quality)
        apply_blank_detect(page, pre.blank_detect)

    return clean


@contextmanager
def _cleaning(
    pages: Sequence[Page],
    config: TorusConfig,
    progress: Callable[[int], None] | None = None,
    is_empty: Callable[[Page], bool] | None = None,
) -> Iterator[Callable[[Page], None]]:
    """Clean the pages side by side; gives a function that waits for one page.

    The queue has no limit: every page image is in memory from the start. Each
    page is cleaned on its own, so the order of work changes nothing. ``progress``
    gets the number of cleaned pages, from the cleaning threads. A page that
    ``is_empty`` accepts is left as it is.
    """
    clean = _page_cleaner(config)
    lock = Lock()
    done = 0

    def work(page: Page) -> None:
        nonlocal done
        if is_empty is None or not is_empty(page):
            clean(page)
        with lock:
            done += 1
            if progress is not None:
                progress(done)

    pool = ThreadPoolExecutor(max_workers=config.pipeline.preprocess.workers)
    try:
        jobs = {page.index: pool.submit(work, page) for page in pages}
        # A page that cannot be cleaned raises here and stops the file.
        yield lambda page: jobs[page.index].result()
    finally:
        # A stopped run must not clean the rest of the file first.
        pool.shutdown(wait=True, cancel_futures=True)


def _fields_for_search(
    template: TemplateConfig,
    page_type: str | None,
    *,
    also: Sequence[str] = (),
    include_all: bool = False,
) -> list[FieldSpec]:
    """Return scored fields routed to a page, or all fields for OCR diagnostics."""
    if include_all:
        return [
            field
            for field in template.scored_fields()
            if field.duplicate_of is None and field.derived is None
        ]
    if page_type is None:
        return []
    return [
        field
        for field in template.scored_fields()
        if field.duplicate_of is None
        and field.derived is None
        and {page_type, *also} & set(field.look_in)
    ]


def _second_type(prediction: PageTypePrediction, config: TorusConfig) -> str | None:
    """The next most likely page type, when the first one is not convincing."""
    if prediction.confidence >= config.pipeline.classify.second_type_below:
        return None
    blank = config.page_types.multi_person.blank_page_type
    others = [t for t, _ in prediction.alternatives if t != prediction.page_type]
    return next((t for t in others if t != blank), None)


def _word_match_page_type(
    page_type: str | None, *, scan_all_fields: bool
) -> str | None:
    """Do not re-filter fields when the caller intentionally scans all routes."""
    return None if scan_all_fields else page_type


def _layout_config_for_fields(
    layout: LayoutConfig, fields: Sequence[FieldSpec]
) -> LayoutConfig:
    """Run checkbox detection only when a routed field needs checkbox data."""
    if layout.checkbox.enabled and not any(
        field.type is FieldType.CHECKBOX for field in fields
    ):
        checkbox = layout.checkbox.model_copy(update={"enabled": False})
        return layout.model_copy(update={"checkbox": checkbox})
    return layout


def _debug_folder(data_root: str) -> Path:
    folder = Path(data_root).expanduser().resolve() / "debug"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _debug_name(document_id: str, ctx: RunContext) -> str:
    """From the content id: a file's own name can be a customer's account number."""
    name = document_id[:12]
    if ctx.overwrite_debug:
        return name
    return name + datetime.now().strftime("-%Y%m%d-%H%M%S-%f")


def run_rectangles_only(path: Path, config: TorusConfig) -> tuple[Path, Path]:
    """Preprocess a PDF, detect layout regions, and save a visual PDF + metadata log.

    This diagnostic entry point intentionally stops before classification, label
    OCR, value reading, mapping, and Excel output. The annotated PDF is rendered
    from the exact preprocessed page images used by layout detection, so box
    coordinates remain aligned even when cleanup changes page geometry.
    """
    if path.suffix.lower() != ".pdf":
        raise IngestError("--rectangles-only requires a PDF input")
    data_root = os.environ.get("TORUS_DATA_DIR", "").strip()
    if not data_root:
        raise IngestError("set TORUS_DATA_DIR to save rectangle diagnostics")

    ing = ingest(path, pipeline=config.pipeline)
    debug_dir = _debug_folder(data_root)
    pdf_out = debug_dir / f"{ing.document.id[:12]}-rectangles.pdf"
    log_out = debug_dir / f"{ing.document.id[:12]}-rectangles.jsonl"
    with _cleaning(ing.document.pages, config) as wait_until_clean:
        for page in ing.document.pages:
            wait_until_clean(page)

    from PIL import ImageDraw

    rendered_pages: list[Any] = []
    with log_out.open("w", encoding="utf-8") as log_file:
        log_file.write(
            json.dumps(
                {
                    "stage": "ingest_preprocess_complete",
                    "page_count": len(ing.document.pages),
                    "dpi": ing.dpi,
                }
            )
            + "\n"
        )
        for page in ing.document.pages:
            layout = detect_layout(page, config.pipeline.layout)
            image = page.image.convert("RGB")
            draw = ImageDraw.Draw(image)
            page_regions: list[dict[str, object]] = []
            line_width = max(2, round(min(image.size) / 700))
            for region in layout.regions:
                box = region.bbox
                coords = (
                    round(box.x0 * image.width),
                    round(box.y0 * image.height),
                    round(box.x1 * image.width),
                    round(box.y1 * image.height),
                )
                draw.rectangle(coords, outline=(255, 0, 0), width=line_width)
                label = f"{region.id} | {region.kind.value}"
                draw.text(
                    (coords[0], max(0, coords[1] - 14)),
                    label,
                    fill=(220, 0, 0),
                )
                page_regions.append(
                    {
                        "region_id": region.id,
                        "kind": region.kind.value,
                        "bbox_normalized": [box.x0, box.y0, box.x1, box.y1],
                    }
                )
            rendered_pages.append(image)
            log_file.write(
                json.dumps(
                    {
                        "stage": "rectangle_detection",
                        "page": page.index + 1,
                        "image_width": image.width,
                        "image_height": image.height,
                        "detector_sources": list(layout.sources),
                        "region_count": len(layout.regions),
                        "regions": page_regions,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if not rendered_pages:
        raise IngestError("PDF contains no pages")
    first, *rest = rendered_pages
    first.save(
        pdf_out,
        format="PDF",
        save_all=True,
        append_images=rest,
        resolution=ing.dpi,
    )
    return pdf_out, log_out


def _hint(spec: FieldSpec) -> ReadHint:
    return ReadHint(
        charset=spec.charset,
        expected_length=spec.length,
        min_length=spec.min_length,
        max_length=spec.max_length,
    )


def _observe_page(
    page: Page,
    ctx: RunContext,
    document_id: str,
    reasons: dict[tuple[str, str], str],
    *,
    funnel: StageFunnel | None = None,
    file_ordinal: int = 0,
    progress: Callable[[str], None] | None = None,
    diagnostic: Callable[[str, object], None] | None = None,
    ocr_only: bool = False,
    saved_pages: dict[int, SavedPage] | None = None,
    also_types: Sequence[str] = (),
) -> list[FieldObservation]:
    """Locate, read, vote, validate and grade every column present on a page."""
    cfg = ctx.config.pipeline
    fields = _fields_for_search(
        ctx.template, page.page_type, also=also_types, include_all=ocr_only
    )
    considered_keys: set[str] = set()

    def record_considered_fields() -> None:
        if funnel is None:
            return
        for field in fields:
            if field.key in considered_keys:
                continue
            considered_keys.add(field.key)
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="fields_considered",
                outcome="considered",
            )

    record_considered_fields()

    def record_page(
        ocr_attempted: bool = False,
        ocr_completed: bool = False,
        ocr_word_count: int = 0,
    ) -> None:
        if funnel is not None:
            funnel.page(
                page_index=page.index,
                rendered=page.has_image,
                blank_skipped=page.blank,
                page_type=page.page_type,
                orientation_applied=page.rotated,
                ocr_attempted=ocr_attempted,
                ocr_completed=ocr_completed,
                ocr_word_count=ocr_word_count,
            )

    def record_unmatched_fields() -> None:
        if funnel is None:
            return
        for field in fields:
            for stage in (
                "labels_matched",
                "value_regions",
                "gemma_boxes",
                "crops_read",
                "crop_read_ok",
            ):
                funnel.field_stage(
                    file_ordinal=file_ordinal,
                    page_index=page.index,
                    field_key=field.key,
                    stage=stage,
                    outcome="none",
                    count=0,
                )
            funnel.validator(
                page_index=page.index,
                field_key=field.key,
                outcome="not_run",
                passed=0,
                failed=0,
            )

    if progress is not None:
        progress(
            f"STEP 4/7 FIND FIELDS: page {page.index + 1}, "
            f"looking for {len(fields)} configured field(s)"
        )
    fallback_scan = False
    names = ctx.readers.names()
    escalation_tiers = [
        tier.model_copy(
            update={"readers": [name for name in tier.readers if name in names]}
        )
        for tier in cfg.escalation.tiers
        if any(name in names for name in tier.readers)
    ]
    active_escalation = cfg.escalation.model_copy(update={"tiers": escalation_tiers})
    secondary_names = {
        reader_name for tier in active_escalation.tiers for reader_name in tier.readers
    }
    initial_names = [name for name in names if name not in secondary_names]
    if not page.has_image:
        record_page()
        record_unmatched_fields()
        return []
    if page.blank:
        if progress is not None:
            progress(f"page {page.index + 1}: blank page; layout and OCR skipped")
        record_page()
        record_unmatched_fields()
        return []
    doubtful_page = page.page_type in ctx.template.review_only_page_types
    if (
        not ocr_only
        and page.page_type == ctx.config.page_types.multi_person.blank_page_type
    ):
        if looks_empty(page.image, cfg.preprocess.blank_detect):
            if progress is not None:
                progress(f"page {page.index + 1}: empty page (both checks); skipped")
            record_page()
            record_unmatched_fields()
            return []
        doubtful_page = True
        if progress is not None:
            progress(
                f"page {page.index + 1}: classified blank but has marks; reading it, "
                "values go to review only"
            )
    if not fields and not ocr_only:
        fields = [
            field
            for field in ctx.template.scored_fields()
            if field.duplicate_of is None and field.derived is None and field.look_in
        ]
        fallback_scan = bool(fields)
        record_considered_fields()
    if not fields:
        if progress is not None:
            progress(
                f"page {page.index + 1}: layout skipped; no configured fields "
                f"for page type {page.page_type or 'unknown'}"
            )
        record_page()
        return []
    if fallback_scan and progress is not None:
        progress(
            f"page {page.index + 1}: FALLBACK_SCAN; no fields configured for "
            f"page type {page.page_type or 'unknown'}; scanning page-routed fields"
        )
    if not names:
        record_page()
        record_unmatched_fields()
        return []

    # Classic layout regions only feed OCR label matching. With no OCR reader
    # (a VLM-only run) nothing reads them, and detection costs minutes a page.
    ocr_label_readers = [
        name
        for name in initial_names
        if ctx.readers.family(name) not in {"stub", "general_vlm", "document_vlm"}
        and ctx.readers.prints_text(name)
    ]
    if ocr_label_readers or not cfg.layout.vision_localization.enabled:
        layout_config = _layout_config_for_fields(cfg.layout, fields)
        layout = detect_layout(page, layout_config)
    else:
        layout = LayoutResult(page_index=page.index)
        if progress is not None:
            progress(
                f"page {page.index + 1}: layout skipped; no OCR reader, "
                "the vision model locates fields"
            )
    if diagnostic is not None:
        diagnostic(
            "layout",
            {
                "page": page.index,
                "regions": [
                    region.model_dump(mode="json", exclude={"label_anchor"})
                    for region in layout.regions
                ],
            },
        )
    label_kinds = frozenset(cfg.layout.anchor.label_kinds)
    # Ask every available OCR reader to inspect each configured label region.
    # The stub reader is for tests and must not participate in real OCR votes.
    label_readers = [
        name
        for name in initial_names
        if ctx.readers.family(name) not in {"stub", "general_vlm", "document_vlm"}
        and ctx.readers.prints_text(name)
    ]
    families = {name: ctx.readers.family(name) for name in names}
    families[_WORD_READER] = "tesseract"
    page_words: list[OcrWord] = []
    word_reader_name: str | None = None
    read_words = getattr(ctx.readers, "read_words", None)
    word_ocr_attempted = False
    word_ocr_completed = False
    if callable(read_words):
        page_region = Region(
            id=f"page-words:{page.index}",
            page_index=page.index,
            bbox=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
            kind=RegionKind.FIELD_VALUE,
        )
        for name in label_readers:
            try:
                words = read_words(name, page.image, page_region, ReadHint())
            except ReaderError as exc:
                word_ocr_attempted = True
                if progress is not None:
                    progress(
                        f"page {page.index + 1}: word_ocr_unavailable "
                        f"reader={name} error_type={type(exc).__name__}"
                    )
                continue
            if words is None:
                continue
            word_ocr_attempted = True
            word_ocr_completed = True
            page_words = words
            word_reader_name = name
            if progress is not None:
                progress(
                    f"page {page.index + 1}: word_ocr "
                    f"reader={name} words={len(page_words)}"
                )
            break
    record_page(word_ocr_attempted, word_ocr_completed, len(page_words))
    label_texts: dict[str, str] = {}
    for region in layout.regions:
        if region.kind.value not in label_kinds:
            continue
        region_words = words_in_box(page_words, region.bbox)
        label_readings: list[Reading] = []
        for name in label_readers:
            if name == word_reader_name and region_words:
                label_readings.append(
                    build_reading(
                        region=region,
                        name=name,
                        version=ctx.readers.version(name),
                        words=region_words,
                        started=time.perf_counter(),
                    )
                )
            else:
                label_readings.append(
                    ctx.readers.read(name, page.image, region, ReadHint())
                )
        label_vote = vote(
            region.id,
            label_readings,
            field_type="label",
            families=families,
        )
        label_text = label_vote.candidate.text.strip()
        if label_text:
            label_texts[region.id] = label_text
        nonempty_readings = sum(
            bool(reading.text.strip()) and reading.error is None
            for reading in label_readings
        )
        if diagnostic is not None:
            diagnostic(
                "label_ocr",
                {
                    "page": page.index,
                    "page_number": page.index + 1,
                    "region": region.id,
                    "reader_results": [
                        {
                            "reader": reading.reader_name,
                            "text": reading.text,
                            "has_text": bool(reading.text.strip()),
                            "characters": len(reading.text.strip()),
                            "error": reading.error is not None,
                            "time_ms": reading.time_ms,
                        }
                        for reading in label_readings
                    ],
                    "voted_text": label_text,
                    "voted_characters": len(label_text),
                    "agreeing_readers": label_vote.candidate.agreeing_readers,
                    "dissenting_readers": label_vote.dissenting_readers,
                    "min_column_agreement": label_vote.min_column_agreement,
                },
            )
            box = region.bbox
            diagnostic(
                "ocr_box",
                OcrBoxRecord(
                    stage="label",
                    page_number=page.index + 1,
                    region_id=region.id,
                    bbox=(f"({box.x0:.4f},{box.y0:.4f},{box.x1:.4f},{box.y1:.4f})"),
                    pdf_label=label_text,
                    excel_field="",
                    placement="label",
                    reader_outputs=tuple(
                        (
                            reading.reader_name,
                            reading.text
                            if reading.error is None and reading.text
                            else "<empty>"
                            if reading.error is None
                            else "<error>",
                        )
                        for reading in label_readings
                    ),
                    voted_text=label_text,
                    agreeing_readers=tuple(label_vote.candidate.agreeing_readers),
                    dissenting_readers=tuple(label_vote.dissenting_readers),
                    min_column_agreement=label_vote.min_column_agreement,
                    normal_flow_selected=None,
                    candidate_status="label",
                ),
            )
        if progress is not None:
            progress(
                f"page {page.index + 1}: label_ocr region={region.id} "
                f"readers={len(label_readings)} "
                f"nonempty={nonempty_readings} "
                f"agreeing={len(label_vote.candidate.agreeing_readers)} "
                f"dissenting={len(label_vote.dissenting_readers)} "
                f"voted_chars={len(label_text)}"
            )

    def report(message: str) -> None:
        if progress is not None:
            progress(f"page {page.index + 1}: {message}")

    def report_localization_review(field_key: str, reason_code: str) -> None:
        report(
            f"field_localization outcome=review field={field_key} reason={reason_code}"
        )
        log.info(
            "field_localization_outcome",
            field_key=field_key,
            page_index=page.index,
            outcome="review",
            reason_code=reason_code,
        )

    label_matches_by_region: dict[str, LabelFieldMatch] = {}

    def report_label_match(region: Region, match: LabelFieldMatch | None) -> None:
        if match is not None:
            label_matches_by_region[region.id] = match
        text = label_texts[region.id]
        text_length = len(text)
        box = region.bbox
        location = f"bbox=({box.x0:.3f},{box.y0:.3f},{box.x1:.3f},{box.y1:.3f})"
        if diagnostic is not None:
            if match is None:
                diagnostic(
                    "field_label_match",
                    LabelMatchRecord(
                        pdf_label=text,
                        excel_field="",
                        page_number=page.index + 1,
                        status="unmatched",
                        match_method="none",
                        score=None,
                        region_id=region.id,
                    ),
                )
            else:
                excel_field = next(
                    field.excel_header
                    for field in fields
                    if field.key == match.field_key
                )
                diagnostic(
                    "field_label_match",
                    LabelMatchRecord(
                        pdf_label=match.label_text,
                        excel_field=excel_field,
                        page_number=page.index + 1,
                        status="matched",
                        match_method=match.kind.value,
                        score=match.score,
                        region_id=region.id,
                    ),
                )
        if match is None:
            report(
                f"label_match region={region.id} {location} "
                f"ocr_chars={text_length} match=none"
            )
            return
        report(
            f"label_match region={region.id} {location} "
            f"ocr_chars={text_length} field={match.field_key} "
            f"kind={match.kind.value} score={match.score:.3f}"
        )

    anchored = anchor_fields(
        layout.regions,
        fields,
        label_texts,
        config=cfg.layout.anchor,
        embedder=ctx.label_embedder,
        on_label_match=report_label_match,
    )
    word_matches = match_label_words(
        page_words,
        fields,
        fuzzy_threshold=cfg.layout.anchor.word_fuzzy_min,
        confusion_map=cfg.layout.anchor.word_confusion_map,
        max_candidates=cfg.layout.anchor.max_word_label_candidates,
        vertical_overlap_min=cfg.layout.anchor.row_y_overlap_min,
        page_type=_word_match_page_type(
            page.page_type,
            scan_all_fields=fallback_scan or ocr_only,
        ),
    )
    if funnel is not None:
        label_outcomes = {field.key: "none" for field in fields}
        for hit in anchored:
            if hit.match is None:
                continue
            outcome = "fuzzy" if hit.match.kind.value == "embedding" else "exact"
            if label_outcomes.get(hit.field_key) != "exact":
                label_outcomes[hit.field_key] = outcome
        for match in word_matches:
            outcome = "exact" if match.method == "matched_exact" else "fuzzy"
            if label_outcomes.get(match.field_key) != "exact":
                label_outcomes[match.field_key] = outcome
        for field in fields:
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="labels_matched",
                outcome=label_outcomes[field.key],
            )
    for match in word_matches:
        report(
            f"field_localization outcome={match.method} "
            f"field={match.field_key} score={match.score:.3f}"
        )
    hybrid_candidates = build_localization_candidates(
        word_matches,
        page_words,
        fields,
        layout.regions,
        page_index=page.index,
        config=cfg.layout.anchor,
        layout_sources=layout.sources,
        label_region_iou_min=cfg.layout.locate_iou,
    )
    if funnel is not None:
        value_region_counts: Counter[str] = Counter(hit.field_key for hit in anchored)
        value_region_counts.update(
            candidate.field_key for candidate in hybrid_candidates
        )
        for field in fields:
            count = value_region_counts[field.key]
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="value_regions",
                outcome="produced" if count else "none",
                count=count,
            )
    gemma_box_counts: Counter[str] = Counter()
    gemma_rejection_counts: Counter[str] = Counter()
    localizer = ctx.readers if isinstance(ctx.readers, FieldLocalizer) else None
    if cfg.layout.vision_localization.enabled and localizer is None:
        for field in fields:
            report_localization_review(field.key, "localization_capability_unavailable")
    elif cfg.layout.vision_localization.enabled:
        reader_name = cfg.layout.vision_localization.reader_name
        if reader_name not in names:
            report(f"field_localization reader={reader_name} error=reader_unavailable")
            for field in fields:
                report_localization_review(field.key, "reader_unavailable")
        elif families[reader_name] != "general_vlm":
            report(
                f"field_localization reader={reader_name} "
                "error=reader_family_not_supported"
            )
            for field in fields:
                report_localization_review(field.key, "reader_family_not_supported")
        elif not hybrid_candidates and not callable(
            getattr(localizer, "localize_page_fields", None)
        ):
            for field in fields:
                report_localization_review(field.key, "no_word_layout_candidates")
        else:
            page_localize = getattr(localizer, "localize_page_fields", None)
            direct_page_localization = callable(page_localize)
            try:
                assert localizer is not None
                live = ctx.live
                image_hook: dict[str, Any] = {}
                if (
                    page.low_quality
                    and cfg.layout.vision_localization.reread_poor_pages
                ):
                    image_hook["poor_image"] = True
                if ctx.images is not None:
                    image_hook["on_image"] = partial(ctx.images.sent, page.index)
                batch = (
                    (
                        page_localize(
                            reader_name,
                            page.image,
                            fields,
                            page_index=page.index,
                            config_hash=ctx.config.config_hash,
                            on_batch=lambda found, p=page.index: live.page_values(
                                p, found.fields
                            ),
                            progress=progress,
                            **image_hook,
                        )
                        if live is not None
                        else page_localize(
                            reader_name,
                            page.image,
                            fields,
                            page_index=page.index,
                            config_hash=ctx.config.config_hash,
                            **image_hook,
                        )
                    )
                    if callable(page_localize)
                    else None
                )
                if batch is None and hybrid_candidates:
                    direct_page_localization = False
                    batch = localizer.localize_fields(
                        reader_name,
                        page.image,
                        hybrid_candidates,
                        page_index=page.index,
                        config_hash=ctx.config.config_hash,
                        padding_fraction=(
                            cfg.layout.vision_localization.candidate_padding_fraction
                        ),
                    )
            except ReaderError as exc:
                # Keep whatever label anchoring already found: a failed page
                # request must not erase every other route to a value.
                if saved_pages is not None:
                    saved_pages[page.index] = SavedPage(
                        index=page.index,
                        page_type=page.page_type,
                        doubtful=doubtful_page,
                        also_types=list(also_types),
                        unread=True,
                    )
                report(
                    f"field_localization reader={reader_name} "
                    f"error_type={type(exc).__name__}"
                )
                for field in fields:
                    report_localization_review(field.key, "request_failed")
                log.warning(
                    "field_localization_unavailable",
                    reader_name=reader_name,
                    page_index=page.index,
                    error_type=type(exc).__name__,
                    status_code="request_failed",
                )
            else:
                if batch is None:
                    report(
                        f"field_localization reader={reader_name} "
                        "error=no_localization_result"
                    )
                    for field in fields:
                        report_localization_review(field.key, "no_localization_result")
                else:
                    replaced: list[TranscribedText] = []
                    if batch.texts and ctx.find_words is not None:
                        try:
                            on_page = ctx.find_words(page.image)
                            placed, replaced, ticks = measure_ticks(
                                place_texts(batch.texts, on_page),
                                page.image,
                                on_page,
                                fields,
                            )
                            if ticks:
                                report(
                                    f"tick boxes measured: {ticks} row(s), "
                                    f"{len(replaced)} answer(s) replaced"
                                )
                        except Exception as exc:  # noqa: BLE001 - only an extra check
                            report(f"second reader FAILED ({type(exc).__name__})")
                        else:
                            batch = batch.model_copy(
                                update={
                                    "texts": placed,
                                    "fields": locate_texts(
                                        placed, fields, page_index=page.index
                                    ),
                                }
                            )
                            report(
                                "second reader: "
                                f"{sum(t.value_box is not None for t in placed)} of "
                                f"{len(placed)} answers found on the page, "
                                f"{sum(t.second_reader_agrees is True for t in placed)}"
                                " read the same"
                            )
                    if batch.texts:
                        extra_fields = locate_off_route(
                            batch.texts,
                            fields,
                            off_route_fields(ctx.template, fields),
                            page_index=page.index,
                        )
                        batch = batch.model_copy(
                            update={"fields": [*batch.fields, *extra_fields]}
                        )
                    if ctx.images is not None:
                        ctx.images.values(page.index, page.image, batch)
                    if saved_pages is not None:
                        saved_pages[page.index] = SavedPage(
                            index=page.index,
                            page_type=page.page_type,
                            doubtful=doubtful_page,
                            unread=bool(batch.rejection_counts.get("request_failed")),
                            also_types=list(also_types),
                            requests=batch.requests,
                            quality=page.quality_score,
                            texts=batch.texts,
                            empty=batch.empty,
                            set_aside=replaced,
                        )
                    for localization in batch.fields:
                        gemma_box_counts[localization.field_key] += 1
                    gemma_rejection_counts.update(batch.rejection_counts)
                    localized_hits = [
                        anchored_from_localization(
                            localization,
                            occurrence_index=index,
                        )
                        for index, localization in enumerate(batch.fields)
                        if localization.page_index == page.index
                    ]
                    if direct_page_localization:
                        anchored = localized_hits
                    else:
                        merged: list[AnchoredField] = []
                        for existing in anchored:
                            matched = next(
                                (
                                    localized
                                    for localized in localized_hits
                                    if localized.field_key == existing.field_key
                                    and bbox_iou(
                                        localized.value_region.bbox,
                                        existing.value_region.bbox,
                                    )
                                    >= cfg.layout.locate_iou
                                    and bbox_iou(
                                        localized.label_region.bbox,
                                        existing.label_region.bbox,
                                    )
                                    >= cfg.layout.locate_iou
                                ),
                                None,
                            )
                            merged.append(matched or existing)
                        for localized in localized_hits:
                            if not any(
                                localized.field_key == existing.field_key
                                and localized.value_region.bbox
                                == existing.value_region.bbox
                                for existing in merged
                            ):
                                merged.append(localized)
                        anchored = merged
                    selected_fields = {hit.field_key for hit in localized_hits}
                    missing = [f.key for f in fields if f.key not in selected_fields]
                    for key in missing:
                        log.info(
                            "field_localization_outcome",
                            field_key=key,
                            page_index=page.index,
                            outcome="review",
                            reason_code="not_selected",
                        )
                    report(
                        f"located by Gemma ({len(selected_fields)}): "
                        f"{', '.join(sorted(selected_fields)) or 'none'}"
                    )
                    report(
                        f"not located on this page ({len(missing)}): "
                        f"{', '.join(missing) or 'none'}"
                    )
                    localization_mode = (
                        "page_boxes" if direct_page_localization else "candidate_select"
                    )
                    report(
                        f"field_localization reader={reader_name} "
                        f"mode={localization_mode} "
                        f"fields={len(localized_hits)} rejected={batch.rejected_count} "
                        f"rejected_by_reason={dict(batch.rejection_counts)} "
                        f"time_ms={batch.time_ms:.1f} cache_hit={batch.cache_hit}"
                    )
                    if diagnostic is not None and localized_hits:
                        diagnostic(
                            "field_localization",
                            {
                                "page": page.index,
                                "regions": [
                                    # Boxes only: the printed label is content.
                                    region.model_dump(
                                        mode="json", exclude={"label_anchor"}
                                    )
                                    for hit in localized_hits
                                    for region in (hit.label_region, hit.value_region)
                                ],
                            },
                        )
    if funnel is not None:
        for field in fields:
            count = gemma_box_counts[field.key]
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="gemma_boxes",
                outcome="proposed" if count else "none",
                count=count,
            )
        for reason_code, count in gemma_rejection_counts.items():
            funnel.rejected_boxes(
                page_index=page.index,
                reason_code=reason_code,
                count=count,
            )
    report(
        f"label_summary regions="
        f"{sum(r.kind.value in label_kinds for r in layout.regions)} "
        f"ocr_nonempty={len(label_texts)} fields_considered={len(fields)} "
        f"anchored={len(anchored)}"
    )
    fingerprint = reader_fingerprint((n, ctx.readers.version(n)) for n in names)
    # Every readable column: text may carry the label of one not expected here.
    by_key = {f.key: f for f in (*off_route_fields(ctx.template, fields), *fields)}
    if diagnostic is not None:
        anchored_label_ids = {hit.label_region.id for hit in anchored}
        for region_id, label_match in label_matches_by_region.items():
            if region_id in anchored_label_ids:
                continue
            spec = by_key[label_match.field_key]
            for placement in RelativePlacement:
                diagnostic(
                    "value_side_candidate",
                    ValueCandidateRecord(
                        pdf_label=label_match.label_text,
                        excel_field=spec.excel_header,
                        page_number=page.index + 1,
                        placement=placement.value,
                        region_id="",
                        bbox="",
                        reader_readings="",
                        voted_value="",
                        reader_agreement=None,
                        normal_flow_selected=False,
                        normal_status="",
                        candidate_status="not_anchored",
                    ),
                )
    out: list[FieldObservation] = []
    processed_field_keys: set[str] = set()
    if progress is not None:
        progress(
            f"STEP 5/7 READ VALUES: page {page.index + 1}, "
            f"{len(anchored)} located value(s)"
        )
    for hit_number, hit in enumerate(anchored, start=1):
        processed_field_keys.add(hit.field_key)
        spec = by_key[hit.field_key]
        region = hit.value_region
        box = region.bbox
        transcribed = (
            hit.localization is not None
            and hit.localization.method == TRANSCRIPTION_METHOD
        )
        vision_reader = cfg.layout.vision_localization.reader_name
        report(
            # Field key only: headers can repeat printed label text, and the
            # console must never echo document text.
            f"field {hit_number}/{len(anchored)} {spec.key}: "
            + (
                "using the page transcription"
                if transcribed
                else "close-up read started"
            )
        )
        report(
            f"value_box field={spec.key} label_region={hit.label_region.id} "
            f"region={region.id} "
            f"bbox=({box.x0:.3f},{box.y0:.3f},{box.x1:.3f},{box.y1:.3f}) "
            f"placement={hit.placement.value}"
        )
        hint = _hint(spec)
        side_regions = {item.placement: item.region for item in hit.side_candidates}
        side_reads: dict[RelativePlacement, tuple[list[Reading], VoteResult]] = {}
        candidate_regions = [region]
        candidate_regions.extend(
            candidate
            for candidate in side_regions.values()
            if candidate.bbox != region.bbox
        )
        candidate_results: list[
            tuple[Region, list[Reading], VoteResult, list[ValidationResult]]
        ] = []
        readings_by_bbox: dict[
            tuple[float, float, float, float], tuple[list[Reading], VoteResult]
        ] = {}
        for candidate_region in candidate_regions:
            bbox_key = (
                candidate_region.bbox.x0,
                candidate_region.bbox.y0,
                candidate_region.bbox.x1,
                candidate_region.bbox.y1,
            )
            if bbox_key in readings_by_bbox:
                candidate_readings, candidate_vote = readings_by_bbox[bbox_key]
            else:
                # A transcribed value has no box of its own, so there is nothing
                # to crop: the transcription is the reading.
                agrees = (
                    hit.localization is not None
                    and hit.localization.second_reader_agrees is True
                )
                candidate_names = (
                    [vision_reader, *([_WORD_READER] if agrees else [])]
                    if transcribed
                    else initial_names
                )
                candidate_readings = (
                    [
                        Reading(
                            region_id=region.id,
                            reader_name=name,
                            reader_version=(
                                ctx.readers.version(name)
                                if name == vision_reader
                                else "words"
                            ),
                            text=hit.localization.value if hit.localization else "",
                        )
                        for name in candidate_names
                    ]
                    if transcribed
                    else [
                        ctx.readers.read(name, page.image, candidate_region, hint)
                        for name in initial_names
                    ]
                )
                candidate_vote = vote(
                    candidate_region.id,
                    candidate_readings,
                    field_type=spec.type.value,
                    families=families,
                )
                readings_by_bbox[bbox_key] = (candidate_readings, candidate_vote)
                for name, reading in zip(
                    candidate_names, candidate_readings, strict=True
                ):
                    if funnel is not None:
                        outcome = (
                            "error"
                            if reading.error is not None
                            else "ok"
                            if reading.text.strip()
                            else "null"
                        )
                        funnel.crop_read(
                            page_index=page.index,
                            field_key=spec.key,
                            outcome=outcome,
                            duration_ms=reading.time_ms,
                        )
                    if diagnostic is not None:
                        diagnostic(
                            "value_read",
                            {
                                "page": page.index,
                                "page_number": page.index + 1,
                                "field": spec.key,
                                "region": candidate_region.id,
                                "reader": name,
                                "text": reading.text,
                                "error": reading.error is not None,
                            },
                        )
                    report(
                        f"value_read field={spec.key} reader={name} "
                        f"has_text={bool(reading.text.strip())} "
                        f"chars={len(reading.text.strip())} "
                        f"error={reading.error is not None}"
                        + (
                            f" reason={reading.error[:200]}"
                            if reading.error is not None
                            else ""
                        )
                        + f" time={reading.time_ms / 1000.0:.0f}s"
                    )
                    if reading.error is not None:
                        report(
                            f"field {hit_number}/{len(anchored)} {spec.key}: "
                            f"close-up read FAILED ({reading.error[:200]})"
                        )
            candidate_validators = (
                run_validators(
                    spec.validators,
                    candidate_vote.candidate.text,
                    ValidationContext(
                        column_key=spec.key,
                        document_id=document_id,
                        page_types=(page.page_type,) if page.page_type else (),
                    ),
                )
                if candidate_vote.candidate.text
                else []
            )
            candidate_results.append(
                (
                    candidate_region,
                    candidate_readings,
                    candidate_vote,
                    candidate_validators,
                )
            )

        # OCR each available nearby box. Prefer a readable candidate, then
        # validator passes, then stronger character agreement. Keep the
        # original geometric choice when evidence ties; this score selects a
        # crop and is not used as a confidence or confirmation probability.
        def candidate_rank(
            item: tuple[Region, list[Reading], VoteResult, list[ValidationResult]],
            original_bbox: BBox = hit.value_region.bbox,
        ) -> tuple[bool, float, float, bool]:
            candidate_region, _, candidate_vote, validations = item
            validation_rate = (
                sum(result.passed for result in validations) / len(validations)
                if validations
                else 0.0
            )
            return (
                bool(candidate_vote.candidate.text.strip()),
                validation_rate,
                candidate_vote.min_column_agreement,
                candidate_region.bbox == original_bbox,
            )

        region, readings, result, validators = max(
            candidate_results, key=candidate_rank
        )
        if funnel is not None:
            read_attempts = sum(len(item[1]) for item in candidate_results)
            readable_crop = any(
                item[2].candidate.text.strip() for item in candidate_results
            )
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=spec.key,
                stage="crops_read",
                outcome="read" if read_attempts else "none",
                count=read_attempts,
            )
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=spec.key,
                stage="crop_read_ok",
                outcome="ok" if readable_crop else "none",
            )
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=spec.key,
                stage="reader_agreement",
                outcome="measured",
                reader_agreement=result.min_column_agreement,
                agreeing_reader_count=len(result.candidate.agreeing_readers),
            )
        if cfg.escalation.enabled and active_escalation.tiers and not transcribed:

            def validate_candidate(
                value: str,
                *,
                validators: tuple[str, ...] = tuple(spec.validators),
                column_key: str = spec.key,
            ) -> list[ValidationResult]:
                if not value.strip():
                    return []
                return run_validators(
                    validators,
                    value,
                    ValidationContext(
                        column_key=column_key,
                        document_id=document_id,
                        page_types=(page.page_type,) if page.page_type else (),
                    ),
                )

            escalation_result = escalate(
                region,
                page.image,
                readings,
                read=ctx.readers.read,
                config=active_escalation,
                critical=spec.critical,
                rules=cfg.voting,
                validate=validate_candidate,
                hint=hint,
                families=families,
                field_type=spec.type.value,
            )
            readings = escalation_result.readings
            result = escalation_result.vote
            validators = validate_candidate(result.candidate.text)
            if escalation_result.escalated:
                report(
                    f"value_escalation field={spec.key} readers="
                    f"{len(readings)} extra={escalation_result.extra_reads} "
                    f"resolved={escalation_result.resolved}"
                )
        report(
            f"value_candidate_selected field={spec.key} region={region.id} "
            f"bbox=({region.bbox.x0:.3f},{region.bbox.y0:.3f},"
            f"{region.bbox.x1:.3f},{region.bbox.y1:.3f}) "
            f"chars={len(result.candidate.text.strip())} "
            f"agreement={result.min_column_agreement:.3f}"
        )
        for placement, candidate_region in side_regions.items():
            bbox_key = (
                candidate_region.bbox.x0,
                candidate_region.bbox.y0,
                candidate_region.bbox.x1,
                candidate_region.bbox.y1,
            )
            side_reads[placement] = readings_by_bbox[bbox_key]
        text = result.candidate.text
        page_read_only = False
        page_value = (
            hit.localization.value.strip() if hit.localization is not None else ""
        )
        if not text.strip() and page_value:
            # The crop read came back empty (often a box that missed the
            # answer), but the model read the value on the whole page. Use that
            # reading; it is held at needs_review below, never confirmed.
            page_read_only = True
            readings = [
                *readings,
                Reading(
                    region_id=region.id,
                    reader_name=cfg.layout.vision_localization.reader_name,
                    reader_version=ctx.readers.version(
                        cfg.layout.vision_localization.reader_name
                    ),
                    text=page_value,
                ),
            ]
            result = vote(
                region.id,
                [reading for reading in readings if reading.text.strip()],
                field_type=spec.type.value,
                families=families,
            )
            validators = run_validators(
                spec.validators,
                result.candidate.text,
                ValidationContext(
                    column_key=spec.key,
                    document_id=document_id,
                    page_types=(page.page_type,) if page.page_type else (),
                ),
            )
            text = result.candidate.text
            report(f"value_page_fallback field={spec.key} chars={len(text)}")
        if diagnostic is not None:
            diagnostic(
                "value_vote",
                {
                    "page": page.index,
                    "page_number": page.index + 1,
                    "field": spec.key,
                    "region": region.id,
                    "voted_chars": len(text),
                    "agreeing_readers": result.candidate.agreeing_readers,
                    "dissenting_readers": result.dissenting_readers,
                    "min_column_agreement": result.min_column_agreement,
                },
            )
        report(
            f"value_vote field={spec.key} region={region.id} "
            f"chars={len(text)} "
            f"agreeing_readers={len(result.candidate.agreeing_readers)}"
        )
        if not text:
            report(
                f"field {hit_number}/{len(anchored)} {spec.key}: "
                "nothing readable; left empty"
            )
            if funnel is not None:
                funnel.validator(
                    page_index=page.index,
                    field_key=spec.key,
                    outcome="not_run",
                    passed=0,
                    failed=0,
                )
            _record_side_candidates(
                diagnostic,
                hit,
                spec,
                side_regions,
                side_reads,
                readings,
                result,
                region,
                normal_status="not_found",
                fallback_scan=fallback_scan,
            )
            _live_final(
                ctx,
                hit,
                spec.key,
                page.index,
                value="",
                status="not_found",
                note="label located, crop read empty",
            )
            continue  # nothing readable: the column stays not_found
        if ocr_only:
            _record_side_candidates(
                diagnostic,
                hit,
                spec,
                side_regions,
                side_reads,
                readings,
                result,
                region,
                normal_status="ocr_only",
                fallback_scan=fallback_scan,
            )
            continue
        agreement = check_agreement(
            result,
            readings,
            critical=spec.critical,
            validator_results=validators,
            rules=cfg.voting,
        )
        if funnel is not None:
            passed = sum(validation.passed for validation in validators)
            failed = len(validators) - passed
            validator_outcome = (
                "not_run" if not validators else "passed" if failed == 0 else "failed"
            )
            funnel.validator(
                page_index=page.index,
                field_key=spec.key,
                outcome=validator_outcome,
                passed=passed,
                failed=failed,
            )
            if validators and failed == 0:
                funnel.field_stage(
                    file_ordinal=file_ordinal,
                    page_index=page.index,
                    field_key=spec.key,
                    stage="validator_pass",
                    outcome="passed",
                )
        extra: list[str] = []
        if ctx.calibrator is None:
            probability, extra = 0.0, [UNCALIBRATED]
        elif ctx.calibrator.is_stale(fingerprint):
            probability, extra = 0.0, [CALIBRATOR_STALE]
        else:
            probability = ctx.calibrator.predict(
                extract_features(result, readings, validators, page.quality_score),
                spec.type.value,
                current_fingerprint=fingerprint,
            )
        if any(reading.error is not None for reading in readings):
            extra.append("MODEL_UNAVAILABLE")
        decision = assign_status(
            located=True,
            vote_result=result,
            agreement=agreement,
            probability=probability,
            thresholds=cfg.confidence,
            has_evidence=True,
        )
        field_status = decision.status
        localization_text = (
            hit.localization.value.strip() if hit.localization is not None else ""
        )
        localization_conflict = bool(
            localization_text
            and _normalise_reading(localization_text) != _normalise_reading(text)
        )
        localization_unverified = cfg.layout.vision_localization.enabled and (
            hit.localization is None or hit.localization.method != "hybrid_word_vlm"
        )
        three_source_unverified = cfg.layout.vision_localization.enabled and not (
            _has_three_source_agreement(
                voted_text=text,
                saved_words=(
                    localization_text
                    or " ".join(words_within_box(page_words, hit.value_region.bbox))
                ),
                readings=readings,
                families=families,
            )
        )
        if localization_unverified:
            field_status = FieldStatus.NEEDS_REVIEW
        if localization_conflict:
            field_status = FieldStatus.NEEDS_REVIEW
        if three_source_unverified:
            field_status = FieldStatus.NEEDS_REVIEW
        if page_read_only:
            field_status = FieldStatus.NEEDS_REVIEW
        _record_side_candidates(
            diagnostic,
            hit,
            spec,
            side_regions,
            side_reads,
            readings,
            result,
            region,
            normal_status=field_status.value,
            fallback_scan=fallback_scan,
        )
        reason_tags = [*decision.reasons, *extra]
        if localization_unverified:
            reason_tags.append("LOCALIZATION_REVIEW")
        if localization_conflict:
            reason_tags.append("LOCALIZATION_TRANSCRIPTION_CONFLICT")
        if three_source_unverified:
            reason_tags.append("THREE_SOURCE_REVIEW")
        if page_read_only:
            reason_tags.append("PAGE_READ_ONLY")
        if fallback_scan:
            reason_tags.append("FALLBACK_SCAN")
        off_route = (
            hit.localization is not None and hit.localization.reason == OFF_ROUTE
        )
        if off_route:
            reason_tags.append("UNEXPECTED_PAGE_TYPE")
        second = hit.localization.second_reader_agrees if hit.localization else None
        if second is not None:
            reason_tags.append(
                "SECOND_READER_AGREES" if second else "SECOND_READER_DIFFERS"
            )
        if page.low_quality:
            reason_tags.append("POOR_PAGE_IMAGE")
        report(
            f"field {hit_number}/{len(anchored)} {spec.key}: "
            f"{len(text)} characters read; status {field_status.value}"
            + (f" ({', '.join(reason_tags)})" if reason_tags else "")
        )
        if reason_tags:
            reasons[(spec.key, region.id)] = ",".join(reason_tags)
        out.append(
            FieldObservation(
                column_key=spec.key,
                region_id=region.id,
                page_index=page.index,
                bbox=region.bbox,
                pdf_label=_hit_label_text(hit),
                text=text,
                confidence=decision.confidence,
                status=field_status,
                anchored=True,
                doubtful_page=doubtful_page,
                off_route=off_route,
                second_reader_agrees=second,
                second_look=hit.localization.second_look if hit.localization else None,
                page_quality=page.quality_score,
                model_confidence=(
                    hit.localization.model_confidence if hit.localization else None
                ),
                page_type=page.page_type,
                validator_results=validators,
                localization_method=(
                    hit.localization_method if hit.localization is not None else None
                ),
                section_id=(
                    hit.localization.section_id
                    if hit.localization is not None
                    else None
                ),
            )
        )
        _live_final(
            ctx,
            hit,
            spec.key,
            page.index,
            value=text,
            status=field_status.value,
            note=",".join(reason_tags),
        )
    if funnel is not None:
        for field in fields:
            if field.key in processed_field_keys:
                continue
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="crops_read",
                outcome="none",
                count=0,
            )
            funnel.field_stage(
                file_ordinal=file_ordinal,
                page_index=page.index,
                field_key=field.key,
                stage="crop_read_ok",
                outcome="none",
            )
            funnel.validator(
                page_index=page.index,
                field_key=field.key,
                outcome="not_run",
                passed=0,
                failed=0,
            )
    return out


def _record_side_candidates(
    diagnostic: Callable[[str, object], None] | None,
    hit: AnchoredField,
    spec: FieldSpec,
    side_regions: Mapping[RelativePlacement, Region],
    side_reads: Mapping[RelativePlacement, tuple[list[Reading], VoteResult]],
    normal_readings: list[Reading],
    normal_vote: VoteResult,
    normal_region: Region,
    *,
    normal_status: str,
    fallback_scan: bool = False,
) -> None:
    """Record OCR from each geometric side and identify the normal selection."""
    if diagnostic is None:
        return

    label_text = _hit_label_text(hit)
    for placement in RelativePlacement:
        candidate_region = side_regions.get(placement)
        is_fallback = candidate_region is None and placement is hit.placement
        if is_fallback:
            candidate_region = normal_region

        if candidate_region is None:
            diagnostic(
                "value_side_candidate",
                ValueCandidateRecord(
                    pdf_label=label_text,
                    excel_field=spec.excel_header,
                    page_number=hit.label_region.page_index + 1,
                    placement=placement.value,
                    region_id="",
                    bbox="",
                    reader_readings="",
                    voted_value="",
                    reader_agreement=None,
                    normal_flow_selected=False,
                    normal_status="",
                    candidate_status="no_region",
                ),
            )
            continue

        normal_selected = candidate_region.bbox == normal_region.bbox
        if candidate_region.bbox == normal_region.bbox:
            readings = normal_readings
            vote_result = normal_vote
        else:
            readings, vote_result = side_reads[placement]
        reader_text = " | ".join(
            f"{reading.reader_name}="
            f"{reading.text if reading.error is None and reading.text else '<empty>'}"
            for reading in readings
        )
        box = candidate_region.bbox
        bbox = f"({box.x0:.4f},{box.y0:.4f},{box.x1:.4f},{box.y1:.4f})"
        candidate_status = (
            "fallback_crop"
            if is_fallback
            else "read"
            if vote_result.candidate.text
            else "empty_read"
        )
        if fallback_scan:
            candidate_status = f"fallback_scan_{candidate_status}"
        diagnostic(
            "ocr_box",
            OcrBoxRecord(
                stage="value",
                page_number=hit.label_region.page_index + 1,
                region_id=candidate_region.id,
                bbox=bbox,
                pdf_label=label_text,
                excel_field=spec.excel_header,
                placement=placement.value,
                reader_outputs=tuple(
                    (
                        reading.reader_name,
                        reading.text
                        if reading.error is None and reading.text
                        else "<empty>"
                        if reading.error is None
                        else "<error>",
                    )
                    for reading in readings
                ),
                voted_text=vote_result.candidate.text,
                agreeing_readers=tuple(vote_result.candidate.agreeing_readers),
                dissenting_readers=tuple(vote_result.dissenting_readers),
                min_column_agreement=vote_result.min_column_agreement,
                normal_flow_selected=normal_selected,
                candidate_status=candidate_status,
            ),
        )
        diagnostic(
            "value_side_candidate",
            ValueCandidateRecord(
                pdf_label=label_text,
                excel_field=spec.excel_header,
                page_number=hit.label_region.page_index + 1,
                placement=placement.value,
                region_id=candidate_region.id,
                bbox=bbox,
                reader_readings=reader_text,
                voted_value=vote_result.candidate.text,
                reader_agreement=vote_result.candidate.confidence,
                normal_flow_selected=normal_selected,
                normal_status=normal_status if normal_selected else "",
                candidate_status=candidate_status,
            ),
        )


def _live_final(
    ctx: RunContext,
    hit: AnchoredField,
    column_key: str,
    page_index: int,
    *,
    value: str,
    status: str,
    note: str,
) -> None:
    """Show a field's final value in the live progress workbook, if one is open."""
    if ctx.live is None:
        return
    located = hit.localization
    ctx.live.final_value(
        column_key,
        page_index,
        pdf_label=located.field_label if located is not None else _hit_label_text(hit),
        section=located.section_id if located is not None else "",
        value=value,
        status=status,
        note=note,
    )


def _hit_label_text(hit: AnchoredField) -> str:
    if hit.match is not None:
        return hit.match.label_text
    if hit.localization is not None:
        return hit.localization.field_label
    return ""


def _normalise_reading(value: str) -> str:
    return normalize_label(value)


def _has_three_source_agreement(
    *,
    voted_text: str,
    saved_words: str | None,
    readings: Sequence[Reading],
    families: Mapping[str, str],
) -> bool:
    """Require the saved OCR words, local VLM, and a non-VLM reader to agree."""
    normalized = _normalise_reading(voted_text)
    if not normalized or saved_words is None:
        return False
    if _normalise_reading(saved_words) != normalized:
        return False

    vlm_agrees = any(
        families.get(reading.reader_name) == "general_vlm"
        and reading.error is None
        and _normalise_reading(reading.text) == normalized
        for reading in readings
    )
    ocr_agrees = any(
        families.get(reading.reader_name) in {"tesseract", "doctr", "handwriting"}
        and reading.error is None
        and bool(reading.text.strip())
        and _normalise_reading(reading.text) == normalized
        for reading in readings
    )
    return vlm_agrees and ocr_agrees


def _attach_reasons(
    row: dict[str, FieldValue], reasons: Mapping[tuple[str, str], str]
) -> dict[str, FieldValue]:
    """Carry consensus reasons onto values the mapper left without one."""
    fixed: dict[str, FieldValue] = {}
    for key, fv in row.items():
        if fv.reason is None and fv.evidence and fv.status.value != "confirmed":
            why = reasons.get((key, fv.evidence[0].region_id))
            if why:
                fv = fv.model_copy(update={"reason": why})
        fixed[key] = fv
    return fixed


def process_file(
    path: Path,
    ctx: RunContext,
    *,
    progress: Callable[[str], None] | None = None,
    ocr_only: bool = False,
    debug_content: bool = False,
    funnel: StageFunnel | None = None,
    file_ordinal: int = 0,
    suppress_debug_log: bool = False,
) -> ExtractionResult:
    """Run one file through the whole pipeline.

    ``progress`` receives short metadata-only messages (stage and page counts,
    never document text).
    """
    started = time.perf_counter()

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    debug_path: Path | None = None
    debug_lock = Lock()  # several pages can report at the same time
    data_root = (
        "" if suppress_debug_log else os.environ.get("TORUS_DATA_DIR", "").strip()
    )
    if ocr_only and not data_root:
        raise IngestError("set TORUS_DATA_DIR to save the OCR workbook and logs")

    matched_labels: list[LabelMatchRecord] = []
    side_value_candidates: list[ValueCandidateRecord] = []
    ocr_boxes: list[OcrBoxRecord] = []
    annotated_pages: dict[int, Any] = {}

    def checkpoint(stage: str, details: object) -> None:
        if debug_content and stage == "field_label_match":
            if isinstance(details, LabelMatchRecord):
                matched_labels.append(details)
            return
        if debug_content and stage == "value_side_candidate":
            if isinstance(details, ValueCandidateRecord):
                side_value_candidates.append(details)
            return
        if debug_content and stage == "ocr_box":
            if isinstance(details, OcrBoxRecord):
                ocr_boxes.append(details)
            return
        if (
            stage in {"layout", "field_localization"}
            and debug_content
            and isinstance(details, Mapping)
            and debug_path is not None
        ):
            page_index = int(details["page"])
            page = document.pages[page_index]
            annotated = annotated_pages.get(page_index)
            image = (
                annotated.copy() if annotated is not None else page.image.convert("RGB")
            )
            from PIL import ImageDraw

            draw = ImageDraw.Draw(image)
            line_width = max(2, round(min(image.size) / 700))
            for region_data in details.get("regions", []):
                box = region_data["bbox"]
                coords = (
                    round(float(box["x0"]) * image.width),
                    round(float(box["y0"]) * image.height),
                    round(float(box["x1"]) * image.width),
                    round(float(box["y1"]) * image.height),
                )
                draw.rectangle(coords, outline=(255, 0, 0), width=line_width)
                draw.text(
                    (coords[0], max(0, coords[1] - 14)),
                    f"{region_data['id']} | {region_data['kind']}",
                    fill=(220, 0, 0),
                )
            annotated_pages[page_index] = image
        safe_stages = {
            "ingest",
            "preprocess",
            "classification",
            "classify",
            "layout",
            "field_localization",
        }
        if debug_path is not None and stage in safe_stages:
            record = json.dumps(
                {"stage": stage, "details": details}, ensure_ascii=False, default=str
            )
            with debug_lock, debug_path.open("a", encoding="utf-8") as report:
                report.write(record + "\n")

    say(f"{path.name}: STEP 1/7 LOAD: reading the file")
    step_started = time.perf_counter()
    cfg = ctx.config
    ing = ingest(path, pipeline=cfg.pipeline)
    document = ing.document
    if data_root:
        debug_path = _debug_folder(data_root) / f"{_debug_name(document.id, ctx)}.jsonl"
        debug_path.write_text("", encoding="utf-8")
    checkpoint(
        "ingest",
        {
            "page_count": len(document.pages),
            "pages": [
                {
                    "index": p.index,
                    "has_image": p.has_image,
                    "width": p.width,
                    "height": p.height,
                }
                for p in document.pages
            ],
        },
    )
    limit = cfg.pipeline.ingest.max_pages
    say(
        f"{path.name}: loaded {len(document.pages)} page(s) at {cfg.pipeline.dpi} dpi"
        + (f" (limit: first {limit})" if limit is not None else "")
        + f" in {time.perf_counter() - step_started:.1f}s"
    )
    done_before: dict[int, SavedPage] = {}
    if ctx.resume is not None and not ocr_only:
        done_before = ctx.resume.reusable_pages(
            document_id=document.id,
            template_id=ctx.template.id,
            config_hash=cfg.config_hash,
        )
    # Pages nobody asked for again need no cleaning, page type or second look.
    untouched: frozenset[int] = frozenset()
    if ctx.only_pages is not None:
        done_before = {i: p for i, p in done_before.items() if i not in ctx.only_pages}
        untouched = frozenset(done_before)
        for page in document.pages:
            if page.index in untouched:
                page.page_type = done_before[page.index].page_type
    to_read = [page for page in document.pages if page.index not in untouched]
    total = len(document.pages)
    say(f"{path.name}: STEP 2/7 CLEAN: straighten, crop and repair the page image")
    step_started = time.perf_counter()

    def cleaned(count: int) -> None:
        say(f"{path.name}: cleaned page {len(untouched) + count}/{total}")
        if count == len(to_read):
            say(f"{path.name}: cleaned in {time.perf_counter() - step_started:.1f}s")

    texts = _embedded_texts(ing.embedded_text)
    classifier: PageClassifier | None = None
    if ocr_only:
        say(
            f"{path.name}: OCR-only mode; skipping page classification and "
            "scanning all pages"
        )
        checkpoint("classify", {"skipped": True, "reason": "ocr_only_diagnostic"})
    else:
        say(f"{path.name}: STEP 3/7 PAGE TYPE: asking what kind of page this is")
        classifier = ctx.classifier or build_page_classifier(
            cfg.page_types, cfg.pipeline.classify, page_text_lookup=texts
        )

    found_empty: set[int] = set()

    def is_empty(page: Page) -> bool:
        """An empty page, known before cleaning: the marks and the classifier agree.

        Any doubt means False: the page is then cleaned and asked about as usual.
        """
        pre = cfg.pipeline.preprocess
        early = pre.blank_detect.before_cleaning_contrast
        if early is None or ocr_only or classifier is None or not page.has_image:
            return False
        faint = pre.blank_detect.model_copy(update={"second_opinion_contrast": early})
        # The usual check as well: it decides again when the page is read.
        if not all(looks_empty(page.image, c) for c in (faint, pre.blank_detect)):
            return False
        prediction = classify_page(classifier, page)
        if prediction.page_type != cfg.page_types.multi_person.blank_page_type:
            page.page_type = None
            return False
        apply_page_quality(page, pre.page_quality)
        found_empty.add(page.index)
        say(f"{path.name}: page {page.index + 1}: empty page; cleaning skipped")
        return True

    def prepare(page: Page) -> list[str]:
        """Report a cleaned page and ask its type; also a second type when unsure."""
        say(
            f"{path.name}: page {page.index + 1}: rotated={page.rotated} "
            f"blank={page.blank} low_quality={page.low_quality}"
        )
        checkpoint(
            "preprocess",
            {
                "page": page.index,
                "blank": page.blank,
                "low_quality": page.low_quality,
                "rotated": page.rotated,
                "quality_score": page.quality_score,
            },
        )
        if classifier is None or page.index in found_empty:
            return []
        prediction = classify_page(classifier, page)
        checkpoint(
            "classification",
            {
                "page": page.index + 1,
                "page_type": prediction.page_type,
                "confidence": prediction.confidence,
                "alternatives": prediction.alternatives,
                "blank": page.blank,
            },
        )
        say(
            f"{path.name}: page {page.index + 1}: type is "
            f"{prediction.page_type} (confidence {prediction.confidence:.2f})"
        )
        second = _second_type(prediction, cfg)
        if second is None:
            return []
        say(f"{path.name}: page {page.index + 1}: unsure, also {second}")
        return [second]

    def find_owners() -> list[PageOwner]:
        """Whose page each one is, from the page types known so far."""
        if ocr_only:
            return []
        typed = [page for page in document.pages if page.page_type]
        persons = assign_persons(typed, cfg.page_types, page_text_lookup=texts)
        one_person = ctx.template.one_person
        return [
            PageOwner(
                page_index=p.page_index,
                person_index=None if one_person else p.person_index,
                person_role=None if one_person else p.person_role,
            )
            for p in persons.pages
        ]

    reasons: dict[tuple[str, str], str] = {}
    observations: list[FieldObservation] = []
    failed_pages: list[int] = []
    saved_pages: dict[int, SavedPage] = {}

    vision = cfg.pipeline.layout.vision_localization

    def readings(pages: list[SavedPage]) -> SavedReadings:
        return SavedReadings(
            file_stem=path.stem,
            document_id=document.id,
            template_id=ctx.template.id,
            # A page limit means the file was not read whole: its length is unknown.
            page_count=len(document.pages) if limit is None else None,
            owners=find_owners(),
            pages=pages,
            config_hash=cfg.config_hash,
            asked=vision.enabled and vision.mode == "ask",
        )

    if ctx.resume is not None and not ocr_only:
        say(
            f"{path.name}: continuing: {len(done_before)} page(s) were already read"
            if done_before
            else f"{path.name}: cannot continue: the file or the settings changed"
        )
    # 0 = no limit: every page has its own place, so none waits for another.
    at_once = cfg.pipeline.pages_at_once or max(1, len(document.pages))
    if ocr_only or debug_content:
        at_once = 1

    def read_page(page: Page, also_types: Sequence[str]) -> _PageWork:
        """Everything read on one page, kept apart from the other pages."""
        work = _PageWork()
        if ctx.images is not None:
            ctx.images.page(page.index, page.page_type, page.image)
        try:
            work.observations = _observe_page(
                page,
                ctx,
                document.id,
                work.reasons,
                funnel=funnel,
                file_ordinal=file_ordinal,
                progress=lambda message: say(f"{path.name}: {message}"),
                diagnostic=checkpoint if debug_path is not None else None,
                ocr_only=ocr_only,
                saved_pages=work.saved,
                also_types=also_types,
            )
        except Exception as exc:  # noqa: BLE001
            # One bad page must not lose the values of all the others.
            work.error = type(exc).__name__
            work.saved = {
                page.index: SavedPage(
                    index=page.index, page_type=page.page_type, unread=True
                )
            }
            log.warning("run_page_failed", stage="run", error_type=work.error)
        return work

    def do_page(page: Page) -> _PageWork:
        started_page = time.perf_counter()
        also_types = prepare(page)
        work = read_page(page, also_types)
        work.also_types = also_types
        work.seconds = time.perf_counter() - started_page
        return work

    works: dict[int, _PageWork] = {}

    def finish(n: int, page: Page, work: _PageWork) -> None:
        """Take over one page's results. Called in page order, never in parallel."""
        works[page.index] = work
        saved_pages.update(work.saved)
        if work.error is not None:
            say(
                f"{path.name}: page {n}/{total} FAILED ({work.error}); "
                "continuing with the next page"
            )
            return
        checkpoint(
            "layout_read_vote_page",
            {
                "page": page.index,
                "observations": [
                    o.model_dump(mode="json")
                    for o in work.observations
                    if o.page_index == page.index
                ],
            },
        )
        if ctx.on_progress is not None and page.index in saved_pages:
            ctx.on_progress(readings(list(saved_pages.values())))
        if page.index in saved_pages and saved_pages[page.index].texts:
            for line in page_summary(saved_pages[page.index], ctx.template):
                say(f"{path.name}: page {n}: {line}")
        say(f"{path.name}: page {n}/{total} done ({work.seconds:.0f}s)")

    def already_read(page: Page) -> _PageWork:
        saved_page = done_before[page.index]
        page.page_type = saved_page.page_type
        return _PageWork(
            observations=list(observe_saved(readings([saved_page]), ctx.template)),
            saved={page.index: saved_page},
        )

    # Every page waits only for its own cleaning and is then sent at once, unless
    # ``pages_at_once`` are already being read. The results are taken over in page
    # order, so timing cannot change the output.
    # pages_at_once: 1 in config/pipeline.yaml reads page after page, as before.
    stopped = Event()
    pool = ThreadPoolExecutor(max_workers=at_once)
    try:
        with _cleaning(to_read, cfg, cleaned, is_empty) as wait_until_clean:

            def clean_then_read(page: Page) -> _PageWork:
                if page.index not in untouched:
                    wait_until_clean(page)
                if stopped.is_set():
                    raise CancelledError
                return do_page(page)

            try:
                jobs = {
                    page.index: pool.submit(clean_then_read, page)
                    for page in document.pages
                    if page.index not in done_before
                }
                for n, page in enumerate(document.pages, start=1):
                    if page.index in jobs:
                        finish(n, page, jobs[page.index].result())
                        continue
                    if page.index not in untouched:
                        wait_until_clean(page)
                        prepare(page)
                    works[page.index] = already_read(page)
                    saved_pages.update(works[page.index].saved)
                    say(f"{path.name}: page {n}/{total}: already read, not sent again")
            finally:
                stopped.set()  # a stopped run sends no further page
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    def incomplete(index: int) -> bool:
        return works[index].error is not None or (
            index in works[index].saved and works[index].saved[index].unread
        )

    # Several pages at once can be too much for the server. Such a page is read
    # once more, alone. When nothing could be read the server is down: no retry.
    if at_once > 1 and not all(incomplete(index) for index in works):
        for page in document.pages:
            if page.index in done_before or not incomplete(page.index):
                continue
            say(f"{path.name}: page {page.index + 1}: not read whole; reading it alone")
            retried = read_page(page, works[page.index].also_types)
            first = works[page.index]
            works[page.index] = retried
            if incomplete(page.index):
                works[page.index] = first
                continue
            saved_pages.update(retried.saved)
            if ctx.on_progress is not None:
                ctx.on_progress(readings(list(saved_pages.values())))
    for page in document.pages:
        observations.extend(works[page.index].observations)
        reasons.update(works[page.index].reasons)
        if works[page.index].error is not None:
            failed_pages.append(page.index + 1)

    checkpoint("classify", [owner.model_dump(mode="json") for owner in find_owners()])
    if failed_pages:
        say(
            f"{path.name}: WARNING: {len(failed_pages)} page(s) FAILED and were not "
            f"read: {', '.join(map(str, failed_pages))}"
        )
    if debug_path is not None:
        if debug_content and annotated_pages:
            ordered_images = [
                annotated_pages[index] for index in sorted(annotated_pages)
            ]
            first_image, *remaining_images = ordered_images
            rectangle_path = debug_path.with_name(f"{debug_path.stem}-rectangles.pdf")
            first_image.save(
                rectangle_path,
                format="PDF",
                save_all=True,
                append_images=remaining_images,
                resolution=ing.dpi,
            )
            say(f"{path.name}: rectangle preview written to {rectangle_path}")
        if debug_content:
            match_path = debug_path.with_name(f"{debug_path.stem}-label-matches.xlsx")
            write_label_matches(
                match_path,
                matched_labels,
                side_value_candidates,
                ocr_boxes=ocr_boxes,
            )
            say(f"{path.name}: sensitive OCR report written to {match_path}")
            say(
                f"{path.name}: WARNING: OCR text and source-page images were "
                f"written under {debug_path.parent}"
            )
        say(f"{path.name}: OCR log written to {debug_path}")
    if ocr_only:
        versions = {n: ctx.readers.version(n) for n in ctx.readers.names()}
        log.info(
            "run_file_ocr_done",
            page_count=len(document.pages),
            stage="ocr",
            status="ok",
        )
        return ExtractionResult(
            document_id=document.id,
            template_id=ctx.template.id,
            rows=[],
            timings_ms={"total": (time.perf_counter() - started) * 1000.0},
            model_versions=versions,
            config_hash=cfg.config_hash,
        )
    look_again = getattr(ctx.readers, "look_again", None)
    if vision.enabled and vision.second_look and callable(look_again):
        kept_images = {page.index: page.image for page in to_read}

        def keep(page: SavedPage) -> None:
            saved_pages[page.index] = page
            if ctx.on_progress is not None:
                ctx.on_progress(readings(list(saved_pages.values())))

        try:
            changed = look_twice(
                dict(saved_pages),
                kept_images,
                ctx.template,
                lambda index, questions: look_again(
                    kept_images[index],
                    questions,
                    page_index=index,
                    progress=lambda message: say(f"{path.name}: {message}"),
                    on_image=(
                        partial(ctx.images.sent, index)
                        if ctx.images is not None
                        else None
                    ),
                ),
                below=vision.second_look_below,
                only_unsure=vision.mode == "ask",
                find_words=ctx.find_words or ctx.find_places,
                say=lambda message: say(f"{path.name}: {message}"),
                on_page=keep,
            )
        except Exception as exc:  # noqa: BLE001
            # The first readings are complete: an extra check must not lose them.
            log.warning(
                "second_look_failed", stage="run", error_type=type(exc).__name__
            )
            say(f"{path.name}: second look FAILED ({type(exc).__name__})")
            changed = {}
        again = {i for i, page in saved_pages.items() if i in changed}
        observations = [o for o in observations if o.page_index not in again]
        for index in sorted(again):
            observations.extend(
                observe_saved(readings([saved_pages[index]]), ctx.template)
            )
    if not ctx.stop_after_reading:
        say(f"{path.name}: STEP 6/7 MAP: placing values into Excel columns")
    saved = readings(
        [
            saved_pages.get(
                p.index,
                SavedPage(
                    index=p.index,
                    page_type=p.page_type,
                    skipped=p.blank
                    or p.page_type == cfg.page_types.multi_person.blank_page_type,
                ),
            )
            for p in document.pages
        ]
    )
    if ctx.on_readings is not None and any(page.texts for page in saved.pages):
        ctx.on_readings(saved)
    if ctx.stop_after_reading:
        return ExtractionResult(
            document_id=document.id,
            template_id=ctx.template.id,
            rows=[],
            timings_ms={"total": (time.perf_counter() - started) * 1000.0},
            model_versions={n: ctx.readers.version(n) for n in ctx.readers.names()},
            config_hash=cfg.config_hash,
        )
    built = build_result(
        saved,
        observations,
        ctx.template,
        ctx.llm_client,
        config_hash=cfg.config_hash,
        by_rule=cfg.pipeline.confidence.confirm_by_rule,
        min_confidence=cfg.pipeline.confidence.confirm_min_model_confidence,
    )
    rows = [_attach_reasons(r, reasons) for r in built.rows]
    built = built.model_copy(update={"rows": rows})
    if ctx.on_result is not None:
        ctx.on_result(saved, built)
    statuses = Counter(fv.status.value for row in rows for fv in row.values())
    say(
        f"{path.name}: {len(rows)} row(s): "
        + (", ".join(f"{n} {s}" for s, n in sorted(statuses.items())) or "no values")
    )
    if funnel is not None:
        for row_index, row in enumerate(rows):
            for field_key, field_value in row.items():
                has_value = (
                    field_value.value is not None
                    and str(field_value.value).strip() != ""
                )
                funnel.final_field(
                    file_ordinal=file_ordinal,
                    row_index=row_index,
                    field_key=field_key,
                    status=field_value.status.value,
                    has_value=has_value,
                )
    checkpoint(
        "mapping",
        [
            {key: value.model_dump(mode="json") for key, value in row.items()}
            for row in rows
        ],
    )

    versions = {n: ctx.readers.version(n) for n in ctx.readers.names()}
    if ctx.llm_client is not None:
        versions["mapper_llm"] = ctx.llm_client.model_id
    log.info(
        "run_file_done",
        page_count=len(document.pages),
        row_count=len(rows),
        stage="run",
        status="ok",
    )
    return built.model_copy(
        update={
            "rows": rows,
            "timings_ms": {"total": (time.perf_counter() - started) * 1000.0},
            "model_versions": versions,
        }
    )


def run_files(
    paths: Sequence[Path],
    ctx: RunContext,
    *,
    progress: Callable[[str], None] | None = None,
    ocr_only: bool = False,
    debug_content: bool = False,
    suppress_debug_log: bool = False,
) -> RunReport:
    """Process each file; one bad file is reported and does not stop the rest."""
    results: list[ExtractionResult] = []
    failed: list[str] = []
    funnel = StageFunnel()
    for file_ordinal, path in enumerate(paths):
        if progress is not None:
            progress(f"FILE {file_ordinal + 1}/{len(paths)}: {path.name}")
        try:
            results.append(
                process_file(
                    path,
                    ctx,
                    progress=progress,
                    ocr_only=ocr_only,
                    debug_content=debug_content,
                    funnel=funnel,
                    file_ordinal=file_ordinal,
                    suppress_debug_log=suppress_debug_log,
                )
            )
        except IngestError as exc:
            log.warning("run_file_failed", stage="run", status="ingest_error")
            failed.append(f"{path.name}: {exc}")
            if progress is not None:
                progress(f"{path.name}: FILE FAILED: {exc}")
    return RunReport(
        results=results,
        files_ok=len(results),
        files_failed=len(failed),
        failed_files=failed,
        funnel=funnel,
    )


def default_llm_client(config: TorusConfig) -> JsonLlmClient | None:
    return build_default_llm_client(config.pipeline.mapping)
