"""Provider-neutral vision-language reader using a local chat endpoint."""

from __future__ import annotations

import json
import math
import os
import statistics
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from PIL import Image

from torus.config.schemas import (
    FieldSpec,
    PreprocessConfig,
    ReaderSpec,
    VisionLocalizationConfig,
)
from torus.core.crop import CropSpec
from torus.core.errors import ReaderError
from torus.core.models import (
    BBox,
    FieldLocalization,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
    ReaderCaps,
    ReadHint,
    Reading,
    Region,
    TranscribedText,
)
from torus.core.remote_llm import load_remote_llm
from torus.logging import get_logger
from torus.preprocess.comb_lines import remove_comb_lines
from torus.preprocess.quality_repair import stretch_levels
from torus.preprocess.strips import strip_boxes
from torus.readers.document_vlm.local_client import (
    LocalDocumentVlmClient,
    VlmCompletion,
    resolve_endpoint_url,
)
from torus.readers.general_vlm.ask_fields import (
    ask_schema,
    build_ask_messages,
    parse_ask_answers,
)
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.localization import (
    localize_page_fields as localize_page_image_fields,
)
from torus.readers.general_vlm.localization import (
    select_localization_candidates,
)
from torus.readers.general_vlm.prompt import build_structured_messages
from torus.readers.general_vlm.second_look import (
    FAILED,
    SECOND_LOOK_SCHEMA,
    Question,
    SecondAnswer,
    build_second_look_messages,
    parse_second_answer,
)
from torus.readers.general_vlm.transcription import (
    TRANSCRIPTION_SCHEMA,
    TranscribedItem,
    build_transcription_messages,
    crop_tile,
    locate_items,
    locate_texts,
    pad_square,
    parse_answers,
    side_boxes,
    split_box,
    tile_boxes,
)

log = get_logger(__name__)

DEFAULT_MODEL = "gemma4:26b"
# Per request. Deliberately generous (4 hours): on a CPU-only server a 26B
# model can take tens of minutes per request, and a timeout throws the work
# away. Runaway answers are stopped by the token cap and the bounded answer
# schema, not by time. Override with TORUS_VLM_TIMEOUT_S.
DEFAULT_TIMEOUT_S = 14400.0
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_NUM_PREDICT = 128
DEFAULT_CROP_MAX_SIDE = 1400
# Output cap for one page batch (key, label, value, two boxes per entry; about
# 100-150 tokens each). A 10-field batch needs ~1500; 4096 leaves room for
# repeated sections while capping a runaway answer at a few minutes on CPU.
DEFAULT_PAGE_NUM_PREDICT = 4096
DEFAULT_NUM_CTX = 16384
DEFAULT_PAGE_MAX_SIDE = 2000
DEFAULT_PAGE_FIELD_BATCH = 10

_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"text": {"type": ["string", "null"]}},
    "required": ["text"],
    "additionalProperties": False,
}


class LocalVlmClient(Protocol):
    def complete(
        self, messages: Sequence[dict[str, Any]], *, image: Image.Image | None = None
    ) -> Completion | VlmCompletion: ...

    def complete_structured(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        image: Image.Image | None,
        schema: dict[str, Any],
        more_images: Sequence[Image.Image] = (),
    ) -> Completion | VlmCompletion: ...


# Far below one written character on a strip: only a truly empty piece is skipped.
_NO_INK = 0.0001
_DARK = 60  # this much darker than the paper counts as ink


def _ink(image: Image.Image) -> float:
    """Share of clearly dark pixels."""
    gray = np.asarray(image.convert("L"))
    if gray.size == 0:
        return 0.0
    return float((gray < float(np.median(gray)) - _DARK).mean())


@dataclass(frozen=True)
class _Part:
    """One request's outcome: its answers, or why there are none."""

    texts: list[TranscribedText] = field(default_factory=list)
    empty: list[TranscribedText] = field(default_factory=list)
    error: ReaderError | None = None


@dataclass
class _PageReading:
    """Reads the pieces of one page; safe to use from several threads."""

    client: LocalVlmClient
    fields: Sequence[FieldSpec]
    config: VisionLocalizationConfig
    page_index: int
    max_side: int
    say: Callable[[str], None]
    on_batch: Callable[[FieldLocalizationBatch], None] | None
    on_image: Callable[[str, BBox, Any], None] | None
    requests: int = 0
    _halves_failed: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def read(self, name: str, page: Image.Image, tile: BBox) -> list[_Part]:
        """The piece, or its two halves when it fails (a shorter answer may fit)."""
        whole = self._request(name, page, tile)
        if whole.error is None:
            return [whole]
        # Both halves failing too means the server, not the piece.
        if self._halves_failed >= 2:
            self.say(f"{name}: FAILED ({str(whole.error)[:200]})")
            return [whole]
        self.say(f"{name}: FAILED ({str(whole.error)[:200]}); reading it as two halves")
        halves = split_box(tile, page.size, rows_only=self.config.cut == "strips")
        parts: list[_Part] = []
        for number, box in enumerate(halves, start=1):
            part = self._request(f"{name}, half {number}", page, box)
            if part.error is not None:
                self.say(f"{name}, half {number}: FAILED ({str(part.error)[:200]})")
                with self._lock:
                    self._halves_failed += 1
            parts.append(part)
        return parts

    def _request(self, name: str, page: Image.Image, tile: BBox) -> _Part:
        asking = self.config.mode == "ask"
        self.say(
            f"{name}: Gemma is looking for {len(self.fields)} field(s)"
            if asking
            else f"{name}: Gemma is transcribing it"
        )
        strips = self.config.cut == "strips"
        cut = crop_tile(page, tile)
        # White margins would only take detail away from a wide strip.
        piece = _downscale(cut if strips else pad_square(cut), self.max_side)
        close_ups: list[Image.Image] = []
        if strips and self._wants_close_ups(cut):
            # The model gives every image the same detail, so a whole strip alone
            # is read worse; its two halves in the same request fix that.
            for side, part in zip(("left", "right"), side_boxes(tile), strict=True):
                half = _downscale(pad_square(crop_tile(page, part)), self.max_side)
                close_ups.append(half)
                if self.on_image is not None:
                    self.on_image(f"{name} {side} close-up", part, half)
        if self.on_image is not None:
            self.on_image(name, tile, piece)
        with self._lock:
            self.requests += 1
        try:
            extra: dict[str, Any] = {}
            if close_ups:
                extra["more_images"] = close_ups
            if isinstance(self.client, LocalDocumentVlmClient):
                extra["token_scores"] = True
            completion = self.client.complete_structured(
                (
                    build_ask_messages(
                        self.fields,
                        close_ups=bool(close_ups),
                        short=self.config.short_prompts,
                    )
                    if asking
                    else build_transcription_messages(close_ups=bool(close_ups))
                ),
                image=piece,
                schema=ask_schema(self.fields) if asking else TRANSCRIPTION_SCHEMA,
                **extra,
            )
            if getattr(completion, "done_reason", None) == "length":
                raise ReaderError("answer was cut off at the output-token limit")
            tokens = getattr(completion, "tokens", ())
            blanks: list[TranscribedItem] = []
            if asking:
                items = parse_ask_answers(completion.text, self.fields, tokens)
            else:
                items, blanks = parse_answers(completion.text, tokens)
            located = locate_items(
                items, self.fields, tile=tile, page_index=self.page_index
            )
        except ReaderError as exc:
            return _Part(error=exc)
        self.say(
            f"{name}: {len(items)} answers read, "
            f"{len(located)} belong to configured fields; "
            f"{len(blanks)} label(s) with nothing written"
        )
        with self._lock:
            self._halves_failed = 0
            if self.on_batch is not None:
                self.on_batch(FieldLocalizationBatch(fields=located))

        def kept(found: Sequence[TranscribedItem]) -> list[TranscribedText]:
            return [
                TranscribedText(
                    section=i.section,
                    label=i.label,
                    value=i.value,
                    piece=tile,
                    asked_field=i.asked_field,
                    model_confidence=i.confidence,
                )
                for i in found
            ]

        return _Part(texts=kept(items), empty=kept(blanks))

    def _wants_close_ups(self, cut: Image.Image) -> bool:
        if self.config.close_ups == "dense":
            return _ink(cut) >= self.config.dense_ink_min
        return self.config.close_ups == "always"


class LocalVlmReader:
    """Local VLM reader with crop transcription and page-box localization."""

    default_name = "local_vlm"
    endpoint_env = "TORUS_LLM_URL"

    def __init__(
        self,
        *,
        device: str = "cpu",
        spec: ReaderSpec | None = None,
        client: LocalVlmClient | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.device = device
        self.name = spec.name if spec is not None else self.default_name
        self._version = (spec.version if spec is not None else None) or "0"
        self._caps = spec.capabilities if spec is not None else ReaderCaps()
        self._model_id = model or (spec.model if spec else None) or DEFAULT_MODEL
        configured_timeout = (
            float(os.environ.get("TORUS_VLM_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
            if timeout_s is None
            else timeout_s
        )
        if not math.isfinite(configured_timeout) or configured_timeout <= 0:
            raise ValueError("VLM timeout must be a positive finite number")
        self._timeout_s = configured_timeout
        self._crop_max_side = int(
            os.environ.get("TORUS_VLM_CROP_MAX_SIDE", str(DEFAULT_CROP_MAX_SIDE))
        )
        if self._crop_max_side <= 0:
            raise ValueError("VLM crop maximum side must be positive")
        self._page_max_side = _positive_env_int(
            "TORUS_VLM_PAGE_MAX_SIDE", DEFAULT_PAGE_MAX_SIDE
        )
        self._page_field_batch = _positive_env_int(
            "TORUS_VLM_PAGE_FIELD_BATCH", DEFAULT_PAGE_FIELD_BATCH
        )
        self._latency_samples_s: deque[float] = deque(maxlen=7)
        self._client = client
        # An injected client (tests) serves both crop and page requests.
        self._page_client: LocalVlmClient | None = client
        self._localization_cache: OrderedDict[str, FieldLocalizationBatch] = (
            OrderedDict()
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def localization_timeout_s(self) -> float:
        return self._timeout_s + 5.0

    @property
    def timeout_s(self) -> float:
        """Use recent successful crop latency after the first request."""
        if not self._latency_samples_s:
            return self._timeout_s
        measured = statistics.median(self._latency_samples_s)
        return min(self._timeout_s, max(1800.0, measured * 5.0 + 300.0))

    def capabilities(self) -> ReaderCaps:
        return self._caps

    def localize_fields(
        self,
        image: Any,
        candidates: Sequence[FieldLocalizationCandidate],
        *,
        page_index: int,
        config_hash: str,
        padding_fraction: float = 0.04,
    ) -> FieldLocalizationBatch:
        return select_localization_candidates(
            self._require_client(),
            _as_rgb(image),
            candidates,
            page_index=page_index,
            config_hash=config_hash,
            model_id=self._model_id,
            cache=self._localization_cache,
            padding_fraction=padding_fraction,
            configured_timeout_s=self._timeout_s,
        )

    def localize_page_fields(
        self,
        image: Any,
        fields: Sequence[FieldSpec],
        *,
        page_index: int,
        config_hash: str,
        on_batch: Callable[[FieldLocalizationBatch], None] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> FieldLocalizationBatch:
        """Locate and read fields in batches of a few fields per request.

        ``on_batch`` (optional) receives each successful batch as soon as it
        arrives, so callers can show progress before the whole page is done.
        ``progress`` (optional) gets one metadata-only line per batch.

        One request for every field makes the model write thousands of JSON
        tokens; a 26B model can take longer than the timeout to do that, and
        then the whole page is lost. Smaller batches each finish quickly, and a
        batch that fails costs only its own fields.
        """
        client = self._require_page_client()
        page = _downscale(_as_rgb(image), self._page_max_side)
        batches = _field_batches(fields, self._page_field_batch)
        merged: list[FieldLocalization] = []
        rejections: Counter[str] = Counter()
        time_ms = 0.0
        all_cached = True
        last_error: ReaderError | None = None
        # (fields, may_split, batch number): a failed batch is retried once as
        # two halves, since a shorter answer is more likely to finish in time.
        pending: deque[tuple[list[FieldSpec], bool, int]] = deque(
            (batch_fields, True, number)
            for number, batch_fields in enumerate(batches, start=1)
        )
        total = len(batches)

        def say(message: str) -> None:
            if progress is not None:
                progress(f"page {page_index + 1}: {message}")

        while pending:
            batch_fields, may_split, number = pending.popleft()
            label = (
                f"batch {number}/{total} ({len(batch_fields)} fields)"
                if may_split
                else f"retry of batch {number}/{total} ({len(batch_fields)} fields)"
            )
            say(
                f"Gemma {label}: started; fields: "
                + ", ".join(field.key for field in batch_fields)
            )
            started = time.perf_counter()
            try:
                batch = localize_page_image_fields(
                    client,
                    page,
                    batch_fields,
                    page_index=page_index,
                    config_hash=config_hash,
                    model_id=self._model_id,
                    cache=self._localization_cache,
                    configured_timeout_s=self._timeout_s,
                )
            except ReaderError as exc:
                last_error = exc
                all_cached = False
                elapsed = time.perf_counter() - started
                # Reader errors carry metadata only (no document text).
                reason = str(exc)[:200]
                if may_split and len(batch_fields) > 1:
                    half = (len(batch_fields) + 1) // 2
                    pending.appendleft((batch_fields[half:], False, number))
                    pending.appendleft((batch_fields[:half], False, number))
                    say(
                        f"Gemma {label}: FAILED after {elapsed:.0f}s ({reason}); "
                        "retrying as two smaller batches"
                    )
                else:
                    rejections["request_failed"] += len(batch_fields)
                    say(f"Gemma {label}: FAILED after {elapsed:.0f}s ({reason})")
                continue
            elapsed = time.perf_counter() - started
            with_value = sum(1 for item in batch.fields if item.value)
            say(
                f"Gemma {label}: ok in {elapsed:.0f}s; located {len(batch.fields)}, "
                f"with value {with_value}, rejected {batch.rejected_count}"
            )
            merged.extend(batch.fields)
            if on_batch is not None:
                try:
                    on_batch(batch)
                except Exception as exc:  # noqa: BLE001 — progress must not stop reading
                    log.warning(
                        "page_batch_callback_failed", error_type=type(exc).__name__
                    )
            rejections.update(batch.rejection_counts)
            time_ms += batch.time_ms
            all_cached = all_cached and batch.cache_hit
        if last_error is not None and not merged:
            raise last_error
        return FieldLocalizationBatch(
            fields=merged,
            rejected_count=sum(rejections.values()),
            rejection_counts=dict(rejections),
            time_ms=time_ms,
            cache_hit=all_cached and bool(batches),
        )

    def transcribe_page_fields(
        self,
        image: Any,
        fields: Sequence[FieldSpec],
        config: VisionLocalizationConfig,
        *,
        page_index: int,
        on_batch: Callable[[FieldLocalizationBatch], None] | None = None,
        progress: Callable[[str], None] | None = None,
        cleanup: PreprocessConfig | None = None,
        on_image: Callable[[str, BBox, Any], None] | None = None,
        reread: bool = False,
    ) -> FieldLocalizationBatch:
        """Transcribe overlapping page pieces and match their labels to fields.

        A piece that fails is read again as two halves (a shorter answer is less
        likely to be cut off); all failing raises.
        """
        client = self._require_page_client()
        page = _as_rgb(image)
        # More cuts along the longer side, so pieces stay close to square.
        rows, cols = config.tile_rows, config.tile_cols
        strips = config.cut == "strips"
        if page.width > page.height:
            rows, cols = (max(1, math.ceil(rows / 2)), 1) if strips else (cols, rows)
        started = time.perf_counter()
        original = page

        def say(message: str) -> None:
            if progress is not None:
                progress(f"page {page_index + 1}: {message}")

        page = _cleaned(page, cleanup, say)
        tiles = (
            strip_boxes(page, rows, config.tile_overlap)
            if strips
            else tile_boxes(rows, cols, config.tile_overlap)
        )
        jobs = [
            (f"piece {number}/{len(tiles)}", page, tile)
            for number, tile in enumerate(tiles, start=1)
        ]
        if reread:
            say("poor image: reading it a second time as scanned")
            jobs += [(f"{name}, as scanned", original, tile) for name, _, tile in jobs]
        if config.skip_empty_pieces:
            inked = [job for job in jobs if _ink(crop_tile(job[1], job[2])) > _NO_INK]
            if len(inked) < len(jobs):
                say(f"{len(jobs) - len(inked)} piece(s) without ink; not sent")
            jobs = inked
        reading = _PageReading(
            client=client,
            fields=fields,
            config=config,
            page_index=page_index,
            max_side=self._page_max_side,
            say=say,
            on_batch=on_batch,
            on_image=on_image,
        )
        workers = min(config.max_concurrent_requests, max(1, len(jobs)))
        if workers == 1:
            done = [reading.read(*job) for job in jobs]
        else:
            # map() keeps page order, so the result does not depend on timing.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                done = list(pool.map(lambda job: reading.read(*job), jobs))
        answered = [part for piece in done for part in piece if part.error is None]
        errors = [part.error for piece in done for part in piece if part.error]
        if errors and not answered:
            raise errors[-1]
        texts = [text for part in answered for text in part.texts]
        return FieldLocalizationBatch(
            fields=locate_texts(texts, fields, page_index=page_index),
            texts=texts,
            empty=[text for part in answered for text in part.empty],
            requests=reading.requests,
            rejected_count=len(errors),
            rejection_counts={"request_failed": len(errors)} if errors else {},
            time_ms=(time.perf_counter() - started) * 1000.0,
        )

    def look_again(
        self,
        image: Any,
        questions: Sequence[Question],
        config: VisionLocalizationConfig,
        *,
        page_index: int,
        cleanup: PreprocessConfig | None = None,
        progress: Callable[[str], None] | None = None,
        on_image: Callable[[str, BBox, Any], None] | None = None,
    ) -> list[SecondAnswer]:
        """One request per question; a failed one leaves the first reading as it is."""
        client = self._require_page_client()
        scanned = _as_rgb(image)

        def say(message: str) -> None:
            if progress is not None:
                progress(f"page {page_index + 1}: {message}")

        # Character-box removal is off here: it takes about 3 seconds a page and the
        # second look is not used now. To use it again, uncomment the next line and
        # remove the one after it.
        # page = _cleaned(scanned, cleanup, lambda message: None)
        page = _cleaned(scanned, _without_boxes(cleanup), lambda message: None)

        def one(job: tuple[int, Question]) -> SecondAnswer:
            number, question = job
            # Clean-up can thin a stroke or drop a dot, so one view stays as scanned:
            # the wide one when the place is known, the close ones when it is not.
            views = [(scanned if question.located else page, question.band)]
            views += [
                (page if question.located else scanned, box) for box in question.close
            ]
            pieces = [
                _downscale(pad_square(crop_tile(source, box)), self._page_max_side)
                for source, box in views
            ]
            if on_image is not None:
                for view, ((_, box), piece) in enumerate(
                    zip(views, pieces, strict=True), start=1
                ):
                    on_image(f"second look {number} view {view}", box, piece)
            extra: dict[str, Any] = {"more_images": pieces[1:]}
            if isinstance(client, LocalDocumentVlmClient):
                extra["token_scores"] = True
            try:
                completion = client.complete_structured(
                    build_second_look_messages(question),
                    image=pieces[0],
                    schema=SECOND_LOOK_SCHEMA,
                    **extra,
                )
                return parse_second_answer(
                    completion.text, getattr(completion, "tokens", ())
                )
            except ReaderError as exc:
                say(f"second look {number}: FAILED ({str(exc)[:200]})")
                return SecondAnswer(FAILED)

        jobs = list(enumerate(questions, start=1))
        workers = min(config.max_concurrent_requests, max(1, len(jobs)))
        if workers == 1:
            return [one(job) for job in jobs]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, jobs))

    def page_localization_timeout_s(self, field_count: int) -> float:
        """Overall budget for all batches of one page, including split retries."""
        batch_count = max(1, math.ceil(field_count / self._page_field_batch))
        # Worst case per batch: the full request plus two half-size retries.
        return batch_count * 3 * self.localization_timeout_s

    def read(self, image: Any, region: Region, hint: ReadHint) -> Reading:
        started = time.perf_counter()
        try:
            crop = _crop_near_square(image, region.bbox, max_side=self._crop_max_side)
            client = self._require_client()
            messages = build_structured_messages(hint)
            completion: Completion | VlmCompletion
            if isinstance(client, LocalDocumentVlmClient):
                completion = client.complete_structured(
                    messages,
                    image=crop,
                    schema=_READ_SCHEMA,
                    timeout_s=self.timeout_s,
                )
            else:
                completion = client.complete_structured(
                    messages, image=crop, schema=_READ_SCHEMA
                )
            self._latency_samples_s.append(time.perf_counter() - started)
            payload = json.loads(completion.text)
            if (
                not isinstance(payload, dict)
                or set(payload) != {"text"}
                or (
                    payload["text"] is not None and not isinstance(payload["text"], str)
                )
            ):
                raise ReaderError("local VLM transcription has an invalid JSON shape")
            text = payload["text"].strip() if payload["text"] is not None else ""
            score = getattr(
                completion,
                "sequence_prob",
                getattr(completion, "raw_score", None),
            )
            error = None
        except ReaderError as exc:
            text, score, error = "", None, str(exc)
        except json.JSONDecodeError:
            text, score, error = "", None, "local VLM transcription was not valid JSON"
        except Exception as exc:  # noqa: BLE001 — soft failure per Reader protocol
            text, score, error = "", None, type(exc).__name__
        return Reading(
            region_id=region.id,
            reader_name=self.name,
            reader_version=self._version,
            text=text,
            char_confidences=None,
            raw_score=score,
            time_ms=(time.perf_counter() - started) * 1000.0,
            error=error,
        )

    def _require_client(self) -> LocalVlmClient:
        if self._client is None:
            self._client = self._build_client(
                _positive_env_int("TORUS_VLM_NUM_PREDICT", DEFAULT_NUM_PREDICT)
            )
        return self._client

    def _require_page_client(self) -> LocalVlmClient:
        if self._page_client is None:
            self._page_client = self._build_client(
                _positive_env_int(
                    "TORUS_VLM_PAGE_NUM_PREDICT", DEFAULT_PAGE_NUM_PREDICT
                )
            )
        return self._page_client

    def _build_client(self, num_predict: int) -> LocalDocumentVlmClient:
        remote = load_remote_llm()
        base = (
            remote.base_url
            if remote is not None
            else resolve_endpoint_url(endpoint_env=self.endpoint_env)
        )
        if base is None:
            raise ReaderError(
                f"{self.endpoint_env} is unset; the local VLM needs a server"
            )
        return LocalDocumentVlmClient(
            base,
            model=self._model_id,
            path=os.environ.get("TORUS_OLLAMA_PATH", "/api/chat"),
            timeout_s=self._timeout_s,
            temperature=0.0,
            keep_alive=os.environ.get("TORUS_OLLAMA_KEEP_ALIVE", DEFAULT_KEEP_ALIVE),
            num_predict=num_predict,
            num_ctx=_positive_env_int("TORUS_OLLAMA_NUM_CTX", DEFAULT_NUM_CTX),
            # Reasoning models (Gemma 4 thinks by default) otherwise write a
            # long hidden reasoning pass before every JSON answer, which is
            # what made page requests run past the timeout. Transcription and
            # box placement do not need it. TORUS_OLLAMA_THINK=true restores it.
            think=_optional_env_bool("TORUS_OLLAMA_THINK", default=False),
        )


def _without_boxes(cleanup: PreprocessConfig | None) -> PreprocessConfig | None:
    """The same clean-up with the character-box removal left out."""
    if cleanup is None:
        return None
    off = cleanup.comb_lines.model_copy(update={"enabled": False})
    return cleanup.model_copy(update={"comb_lines": off})


def _cleaned(
    page: Image.Image, cleanup: PreprocessConfig | None, say: Callable[[str], None]
) -> Image.Image:
    """The page as the model should see it; layout detection still needs the rulings.

    Clean-up only helps: if it breaks, the page is still read as it is.
    """
    try:
        if cleanup is not None and cleanup.comb_lines.enabled:
            page, removed = remove_comb_lines(page, cleanup.comb_lines)
            say(f"character-box lines removed from {removed.combs} row(s)")
        if cleanup is not None and cleanup.levels.enabled:
            page = stretch_levels(page, cleanup.levels)
            say("ink darkened and paper whitened")
    except Exception as exc:  # noqa: BLE001
        say(f"clean-up FAILED ({type(exc).__name__}); reading the page without it")
    return page


def _optional_env_bool(name: str, *, default: bool | None = None) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    value = int(raw) if raw else default
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _field_batches(fields: Sequence[FieldSpec], size: int) -> list[list[FieldSpec]]:
    items = list(fields)
    return [items[start : start + size] for start in range(0, len(items), size)]


def _downscale(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink a full page for the page request; boxes are fractions, so unaffected."""
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _crop_near_square(image: Any, bbox: BBox, *, max_side: int) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise ReaderError("local VLM reader needs a PIL image")
    mode = image.mode if image.mode in {"L", "RGB"} else "RGB"
    spec = CropSpec.from_image(
        image,
        bbox,
        output_mode=mode,
        max_side=max_side,
    )
    crop = spec.crop(image)
    side = max(crop.size)
    canvas = Image.new(crop.mode, (side, side), 255 if crop.mode == "L" else "white")
    offset = ((side - crop.width) // 2, (side - crop.height) // 2)
    canvas.paste(crop, offset)
    canvas.info.update(crop.info)
    transforms = canvas.info.get("_torus_image_transforms", ())
    canvas.info["_torus_image_transforms"] = (*transforms, "pad_to_square:white")
    canvas.info["_torus_image_version"] = "provided_image:crop:square_padded"
    return canvas


def _as_rgb(image: Any) -> Image.Image:
    convert = getattr(image, "convert", None)
    if not callable(convert):
        raise ReaderError("local VLM reader needs a PIL-like image")
    rgb: Image.Image = convert("RGB")
    return rgb


def make_create_reader(
    default_model: str,
) -> Callable[..., LocalVlmReader]:
    """Bind a default server tag while retaining config overrides."""

    def create_reader(
        *, device: str, spec: ReaderSpec, client: LocalVlmClient | None = None
    ) -> LocalVlmReader:
        return LocalVlmReader(
            device=device,
            spec=spec,
            client=client,
            model=spec.model or default_model,
        )

    return create_reader


create_reader = make_create_reader(DEFAULT_MODEL)
