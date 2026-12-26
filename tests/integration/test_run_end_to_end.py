"""P8.6: synthetic page -> pipeline -> Excel (no real data, fake readers)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from openpyxl import load_workbook
from PIL import Image
from tests.fixtures.synth import generate_label_anchor_page
from tests.fixtures.synth.types import SynthPage

from torus.classify.factory import DisabledPageClassifier
from torus.cli import main
from torus.config import load_config
from torus.config.schemas import (
    FieldSpec,
    TemplateConfig,
    TorusConfig,
    VisionLocalizationConfig,
)
from torus.consensus.calibrate import (
    FEATURE_NAMES,
    Calibrator,
    LogisticModel,
    reader_fingerprint,
)
from torus.core.errors import ReaderError
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    Document,
    FieldLocalization,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
    Page,
    ReadHint,
    Reading,
    Region,
)
from torus.core.types import FieldType
from torus.layout.detect import LayoutResult
from torus.output.excel import write_blank_template, write_workbook
from torus.readers.classic.common import OcrWord
from torus.service.run import RunContext, collect_inputs, run_files


def _iou(a: Region, b: Region) -> float:
    iw = max(0.0, min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0))
    ih = max(0.0, min(a.bbox.y1, b.bbox.y1) - max(a.bbox.y0, b.bbox.y0))
    inter = iw * ih
    area_a = (a.bbox.x1 - a.bbox.x0) * (a.bbox.y1 - a.bbox.y0)
    area_b = (b.bbox.x1 - b.bbox.x0) * (b.bbox.y1 - b.bbox.y0)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


class FakeReaders:
    """Returns the generator's truth text for the best-overlapping region."""

    def __init__(self, page: SynthPage, names: dict[str, str]) -> None:
        self._page = page
        self._names = names  # reader name -> family

    def names(self) -> list[str]:
        return list(self._names)

    def family(self, name: str) -> str:
        return self._names[name]

    def version(self, name: str) -> str:
        return "1"

    def prints_text(self, name: str) -> bool:
        return True

    def read_words(
        self, name: str, image: object, region: Region, hint: ReadHint
    ) -> list[OcrWord]:
        _ = name, image, region, hint
        return [
            OcrWord(
                item.text,
                item.region.bbox,
                confidence=0.99,
                line=index // 2,
            )
            for index, item in enumerate(self._page.regions)
            if item.text
        ]

    def read(self, name: str, image: object, region: Region, hint: ReadHint) -> Reading:
        best = max(self._page.regions, key=lambda t: _iou(region, t.region))
        ok = _iou(region, best.region) >= 0.5
        return Reading(
            region_id=region.id,
            reader_name=name,
            reader_version="1",
            text=(best.text or "") if ok else "",
            raw_score=0.99 if ok else None,
        )


class FakeLabelEmbedder:
    model_id = "synthetic"

    def embed(self, text: str) -> np.ndarray:
        return np.asarray([1.0], dtype=np.float32)

    def similarity(self, a: str, b: str) -> float:
        return 0.0


def _spec(key: str, header: str, col: int, syn: list[str]) -> FieldSpec:
    return FieldSpec(
        key=key,
        excel_header=header,
        excel_col=col,
        description=header,
        type=FieldType.TEXT,
        critical=True,
        synonyms=syn,
        look_in=["application_form"],
    )


def _template() -> TemplateConfig:
    return TemplateConfig(
        id="synth_t",
        fields=[
            _spec("person_name", "Name", 1, ["Name", "Full Name", "Applicant Name"]),
            _spec("mobile_no", "Mobile No", 2, ["Mobile", "Mob. No.", "Cell"]),
            _spec("address_pincode", "PIN", 3, ["PIN Code", "Pincode", "Zip"]),
        ],
    )


def _config(template: TemplateConfig) -> TorusConfig:
    config = load_config()
    vision_localization = config.pipeline.layout.vision_localization.model_copy(
        update={"enabled": False}
    )
    layout = config.pipeline.layout.model_copy(
        update={"vision_localization": vision_localization}
    )
    pipeline = config.pipeline.model_copy(update={"layout": layout})
    return config.model_copy(
        update={"pipeline": pipeline, "templates": {template.id: template}}
    )


def _calibrator(readers: FakeReaders) -> Calibrator:
    n = len(FEATURE_NAMES)
    model = LogisticModel(
        mean=[0.0] * n,
        scale=[1.0] * n,
        coef=[0.0] * n,
        intercept=10.0,  # near-certain: synthetic stand-in for a fitted model
        n_samples=2,
        n_correct=1,
    )
    fp = reader_fingerprint((name, "1") for name in readers.names())
    return Calibrator(
        feature_names=list(FEATURE_NAMES), reader_fingerprint=fp, global_model=model
    )


@pytest.fixture
def page_png(tmp_path: Path) -> tuple[Path, SynthPage]:
    page = generate_label_anchor_page(seed=3, field_count=3)
    path = tmp_path / "in" / "page.png"
    path.parent.mkdir()
    page.image.save(path)
    return path, page


@pytest.fixture(autouse=True)
def _truth_layout(
    monkeypatch: pytest.MonkeyPatch, page_png: tuple[Path, SynthPage]
) -> None:
    """Layout = the generator's truth regions, so this tests the glue only.

    Classic detection on this page can pick a merged line that also covers the
    label (a P4.2 matter, reported separately), which would hide what P8.6 does.
    """
    _, page = page_png

    def fake_detect(p: object, cfg: object = None, **_: object) -> LayoutResult:
        return LayoutResult(
            page_index=0,
            regions=[t.region for t in page.regions],
            sources=("truth",),
        )

    monkeypatch.setattr("torus.service.run.detect_layout", fake_detect)


def _ctx(
    page: SynthPage, names: dict[str, str], *, calibrate: bool = False
) -> RunContext:
    template = _template()
    readers = FakeReaders(page, names)
    return RunContext(
        config=_config(template),
        template=template,
        readers=readers,
        classifier=DisabledPageClassifier("application_form"),
        calibrator=_calibrator(readers) if calibrate else None,
        label_embedder=FakeLabelEmbedder(),
    )


def test_uncalibrated_run_writes_values_but_never_confirms(
    tmp_path: Path, page_png: tuple[Path, SynthPage]
) -> None:
    path, page = page_png
    ctx = _ctx(page, {"fake_a": "fam_a", "fake_b": "fam_b"})
    report = run_files(collect_inputs(path), ctx)
    assert report.files_ok == 1 and report.files_failed == 0

    out = tmp_path / "o.xlsx"
    tpl = write_blank_template(ctx.template, tmp_path / "t.xlsx")
    write_workbook(tpl, out, ctx.template, report.results, ctx.config.pipeline.output)

    row = report.results[0].rows[0]
    assert {fv.status.value for fv in row.values()} <= {"needs_review", "not_found"}
    found = [fv for fv in row.values() if fv.value]
    assert found, "anchored fields should have been read"
    assert all("uncalibrated" in (fv.reason or "") for fv in found)
    assert all(fv.evidence for fv in found)  # every filled cell has evidence
    assert {fv.value for fv in found} <= {t.text for t in page.regions}
    ws = load_workbook(out).worksheets[0]
    cells = {c.value for r in ws.iter_rows(min_row=2) for c in r if c.value}
    assert cells == {fv.value for fv in found}


def test_local_vision_fallback_reads_crop_and_preserves_section_evidence(
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, page = page_png

    class LocalizingReaders(FakeReaders):
        localization_calls = 0

        def localize_fields(
            self,
            name: str,
            image: object,
            candidates: list[FieldLocalizationCandidate],
            *,
            page_index: int,
            config_hash: str,
            padding_fraction: float,
        ) -> FieldLocalizationBatch:
            assert name == "local_vlm"
            assert image.size == page.image.size
            assert config_hash
            assert padding_fraction >= 0.0
            self.localization_calls += 1
            localized = []
            for candidate in candidates:
                localized.append(
                    FieldLocalization(
                        field_key=candidate.field_key,
                        field_label=candidate.field_label,
                        section_id="synthetic_form",
                        page_index=page_index,
                        label_bbox=candidate.label_bbox,
                        value_bbox=candidate.value_bbox,
                        value=candidate.value,
                        method="hybrid_word_vlm",
                    )
                )
            return FieldLocalizationBatch(fields=localized)

    def localization_layout(p: object, cfg: object = None, **_: object) -> LayoutResult:
        return LayoutResult(
            page_index=0,
            regions=[item.region for item in page.regions],
            sources=("classic",),
        )

    monkeypatch.setattr("torus.service.run.detect_layout", localization_layout)
    readers = LocalizingReaders(
        page,
        {"local_vlm": "general_vlm", "fake_print": "tesseract"},
    )
    ctx = _ctx(page, readers._names)
    ctx.readers = readers
    layout_config = ctx.config.pipeline.layout.model_copy(
        update={
            "vision_localization": VisionLocalizationConfig(
                enabled=True,
                reader_name="local_vlm",
            )
        }
    )
    pipeline_config = ctx.config.pipeline.model_copy(update={"layout": layout_config})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline_config})

    report = run_files([path], ctx)

    assert report.files_ok == 1 and report.files_failed == 0
    assert readers.localization_calls == 1
    found = [value for value in report.results[0].rows[0].values() if value.value]
    assert found
    assert all(value.status.value != "confirmed" for value in found)
    evidence_metadata = [
        (value.column_key, item.localization_method, item.section_id)
        for value in found
        for item in value.evidence
    ]
    assert all(
        any(
            item.localization_method == "hybrid_word_vlm"
            and item.section_id == "synthetic_form"
            for item in value.evidence
        )
        for value in found
    ), evidence_metadata


def test_gemma_page_boxes_are_used_without_hybrid_candidates(
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, page = page_png

    class PageLocalizingReaders(FakeReaders):
        page_localization_calls = 0

        def localize_fields(
            self,
            name: str,
            image: object,
            candidates: list[FieldLocalizationCandidate],
            *,
            page_index: int,
            config_hash: str,
            padding_fraction: float,
        ) -> FieldLocalizationBatch:
            _ = name, image, candidates, page_index, config_hash, padding_fraction
            raise AssertionError("direct page localization should be preferred")

        def localize_page_fields(
            self,
            name: str,
            image: object,
            fields: list[FieldSpec],
            *,
            page_index: int,
            config_hash: str,
        ) -> FieldLocalizationBatch:
            assert name == "local_vlm"
            assert image.size == page.image.size
            assert config_hash
            self.page_localization_calls += 1
            regions = {truth.region.id: truth.region for truth in page.regions}
            localizations = []
            field_rows = page.meta["fields"]
            for entry in field_rows:
                spec = next(
                    (field for field in fields if field.key == entry["field_key"]),
                    None,
                )
                if spec is None:
                    continue
                label_region = regions[entry["label_region_id"]]
                value_region = regions[entry["value_region_id"]]
                localizations.append(
                    FieldLocalization(
                        field_key=spec.key,
                        field_label=entry["label_drawn"],
                        section_id="synthetic_form",
                        page_index=page_index,
                        label_bbox=label_region.bbox,
                        value_bbox=value_region.bbox,
                        method="gemma_page_vlm",
                    )
                )
            return FieldLocalizationBatch(fields=localizations)

    def localization_layout(p: object, cfg: object = None, **_: object) -> LayoutResult:
        return LayoutResult(
            page_index=0,
            regions=[item.region for item in page.regions],
            sources=("pdf_text",),
        )

    monkeypatch.setattr("torus.service.run.detect_layout", localization_layout)
    readers = PageLocalizingReaders(
        page,
        {"local_vlm": "general_vlm", "fake_print": "tesseract"},
    )
    ctx = _ctx(page, readers._names)
    ctx.readers = readers
    localization = VisionLocalizationConfig(enabled=True, reader_name="local_vlm")
    layout = ctx.config.pipeline.layout.model_copy(
        update={"vision_localization": localization}
    )
    pipeline = ctx.config.pipeline.model_copy(update={"layout": layout})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline})
    progress: list[str] = []

    report = run_files([path], ctx, progress=progress.append)

    assert report.files_ok == 1
    assert readers.page_localization_calls == 1
    assert any("mode=page_boxes" in message for message in progress)
    found = [value for value in report.results[0].rows[0].values() if value.value]
    assert found
    assert all(value.status.value != "confirmed" for value in found)


def _vision_ctx(page: SynthPage, readers: FakeReaders) -> RunContext:
    ctx = _ctx(page, readers._names)
    ctx.readers = readers
    localization = VisionLocalizationConfig(enabled=True, reader_name="local_vlm")
    layout = ctx.config.pipeline.layout.model_copy(
        update={"vision_localization": localization}
    )
    pipeline = ctx.config.pipeline.model_copy(update={"layout": layout})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline})
    return ctx


def test_gemma_only_uses_page_value_when_crop_read_is_empty(
    page_png: tuple[Path, SynthPage],
) -> None:
    """Gemma is the only reader and its box misses the answer: keep its page read."""
    path, page = page_png
    regions = {truth.region.id: truth for truth in page.regions}
    missed_box = BBox(x0=0.90, y0=0.94, x1=0.98, y1=0.98)

    class GemmaOnlyReaders(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("direct page localization should be preferred")

        def localize_page_fields(
            self,
            name: str,
            image: object,
            fields: list[FieldSpec],
            *,
            page_index: int,
            config_hash: str,
        ) -> FieldLocalizationBatch:
            keys = {field.key for field in fields}
            return FieldLocalizationBatch(
                fields=[
                    FieldLocalization(
                        field_key=entry["field_key"],
                        field_label=entry["label_drawn"],
                        section_id="synthetic_form",
                        page_index=page_index,
                        label_bbox=regions[entry["label_region_id"]].region.bbox,
                        value_bbox=missed_box,
                        value=regions[entry["value_region_id"]].text or "",
                        method="gemma_page_vlm",
                    )
                    for entry in page.meta["fields"]
                    if entry["field_key"] in keys
                ]
            )

    readers = GemmaOnlyReaders(page, {"local_vlm": "general_vlm"})
    progress: list[str] = []

    report = run_files([path], _vision_ctx(page, readers), progress=progress.append)

    found = [value for value in report.results[0].rows[0].values() if value.value]
    assert found
    assert {value.value for value in found} <= {t.text for t in page.regions}
    assert all(value.status.value == "needs_review" for value in found)
    assert all("PAGE_READ_ONLY" in (value.reason or "") for value in found)
    assert any("value_page_fallback" in line for line in progress)


def test_gemma_only_run_writes_live_progress_and_skips_layout(
    page_png: tuple[Path, SynthPage],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.output.live import STAGE_FINAL, LiveSheet

    path, page = page_png
    regions = {truth.region.id: truth for truth in page.regions}

    def no_layout(*args: object, **kwargs: object) -> LayoutResult:
        raise AssertionError("layout must be skipped without an OCR reader")

    monkeypatch.setattr("torus.service.run.detect_layout", no_layout)

    class BatchingGemma(FakeReaders):
        batches_reported = 0

        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("direct page localization should be preferred")

        def localize_page_fields(
            self,
            name: str,
            image: object,
            fields: list[FieldSpec],
            *,
            page_index: int,
            config_hash: str,
            on_batch: object = None,
            progress: object = None,
        ) -> FieldLocalizationBatch:
            keys = {field.key for field in fields}
            found = [
                FieldLocalization(
                    field_key=entry["field_key"],
                    field_label=entry["label_drawn"],
                    section_id="synthetic_form",
                    page_index=page_index,
                    label_bbox=regions[entry["label_region_id"]].region.bbox,
                    value_bbox=regions[entry["value_region_id"]].region.bbox,
                    value=regions[entry["value_region_id"]].text or "",
                    method="gemma_page_vlm",
                )
                for entry in page.meta["fields"]
                if entry["field_key"] in keys
            ]
            batch = FieldLocalizationBatch(fields=found)
            if callable(on_batch):
                on_batch(batch)
                self.batches_reported += 1
            return batch

    readers = BatchingGemma(page, {"local_vlm": "general_vlm"})
    ctx = _vision_ctx(page, readers)
    ctx.live = LiveSheet(tmp_path / "out.live.xlsx", ctx.template)

    report = run_files([path], ctx)

    assert readers.batches_reported == 1
    found = [value for value in report.results[0].rows[0].values() if value.value]
    assert found
    rows = list(
        load_workbook(ctx.live.path).active.iter_rows(min_row=2, values_only=True)
    )
    assert rows and all(row[6] == STAGE_FINAL for row in rows)
    assert {row[5] for row in rows if row[5]} <= {t.text for t in page.regions}


def test_failed_gemma_page_request_keeps_label_anchors(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png

    class FailingPageLocalizer(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("direct page localization should be preferred")

        def localize_page_fields(self, *args: object, **kwargs: object) -> None:
            raise ReaderError("local document VLM request failed: HTTP 404")

    readers = FailingPageLocalizer(
        page, {"local_vlm": "general_vlm", "fake_print": "tesseract"}
    )

    report = run_files([path], _vision_ctx(page, readers))

    found = [value for value in report.results[0].rows[0].values() if value.value]
    assert found, "label-anchored fields must survive a failed page request"


def test_local_vision_failure_reports_sanitized_request_error(
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, page = page_png

    class FailingLocalizer(FakeReaders):
        def localize_fields(
            self,
            name: str,
            image: object,
            candidates: list[FieldLocalizationCandidate],
            *,
            page_index: int,
            config_hash: str,
            padding_fraction: float,
        ) -> FieldLocalizationBatch:
            _ = name, image, candidates, page_index, config_hash, padding_fraction
            raise ReaderError("local document VLM request failed: HTTP 404")

    def localization_layout(p: object, cfg: object = None, **_: object) -> LayoutResult:
        return LayoutResult(
            page_index=0,
            regions=[item.region for item in page.regions],
            sources=("classic",),
        )

    monkeypatch.setattr("torus.service.run.detect_layout", localization_layout)
    readers = FailingLocalizer(
        page, {"local_vlm": "general_vlm", "fake_print": "tesseract"}
    )
    ctx = _ctx(page, readers._names)
    ctx.readers = readers
    localization = VisionLocalizationConfig(enabled=True, reader_name="local_vlm")
    layout = ctx.config.pipeline.layout.model_copy(
        update={"vision_localization": localization}
    )
    pipeline = ctx.config.pipeline.model_copy(update={"layout": layout})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline})
    progress: list[str] = []

    report = run_files([path], ctx, progress=progress.append)

    assert report.files_ok == 1
    assert any("error_type=ReaderError" in line for line in progress)
    assert "status_code='request_failed'" in caplog.text
    assert "model_unavailable" not in caplog.text


def test_run_progress_reports_ocr_stages_without_document_text(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png
    progress: list[str] = []

    run_files(
        [path],
        _ctx(page, {"fake_a": "fam_a", "fake_b": "fam_b"}),
        progress=progress.append,
    )

    output = "\n".join(progress)
    assert "label_match" in output
    assert "label_summary" in output
    assert "value_box" in output
    assert "value_read" in output
    assert "value_vote" in output
    assert all(item.text not in output for item in page.regions if item.text)


def test_default_debug_outputs_contain_no_ocr_text_or_page_images(
    tmp_path: Path,
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, page = page_png
    data_dir = tmp_path / "torus-data"
    monkeypatch.setenv("TORUS_DATA_DIR", str(data_dir))

    report = run_files(
        [path],
        _ctx(page, {"fake_a": "fam_a", "fake_b": "fam_b"}),
    )

    assert report.files_ok == 1
    debug_files = list((data_dir / "debug").iterdir())
    assert len(debug_files) == 1
    assert debug_files[0].suffix == ".jsonl"
    diagnostic = debug_files[0].read_text(encoding="utf-8")
    assert all(item.text not in diagnostic for item in page.regions if item.text)


def test_stage_funnel_aggregates_without_debug_content(
    tmp_path: Path,
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, page = page_png
    data_dir = tmp_path / "torus-data"
    monkeypatch.setenv("TORUS_DATA_DIR", str(data_dir))
    caplog.set_level(logging.INFO)

    report = run_files(
        [path],
        _ctx(page, {"fake_a": "fam_a", "fake_b": "fam_b"}),
        suppress_debug_log=True,
    )

    assert report.files_ok == 1
    assert report.funnel.counts()["fields_considered"] > 0
    assert "torus_page_stage" in caplog.text
    assert "torus_field_stage" in caplog.text
    assert "file_hash=" not in caplog.text
    assert "document_id=" not in caplog.text
    assert all(item.text not in caplog.text for item in page.regions if item.text)
    assert not (data_dir / "debug").exists()
    assert not list((data_dir / "debug").glob("*.pdf"))
    assert not list((data_dir / "debug").glob("*.xlsx"))


def test_page_scoped_fields_fallback_on_other_page_types(
    page_png: tuple[Path, SynthPage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, page = page_png
    base = _template()
    mobile = base.field("mobile_no")
    assert mobile is not None
    template = base.model_copy(
        update={"fields": [mobile.model_copy(update={"look_in": ["application_form"]})]}
    )
    blank = Image.new("RGB", page.image.size, "white")
    pages = [
        Page(index=0, width=blank.width, height=blank.height),
        Page(index=1, width=page.image.width, height=page.image.height),
    ]
    pages[0].bind_image(blank)
    pages[1].bind_image(page.image.copy())
    document = Document(id="synthetic-document", source_path=str(path), pages=pages)
    ingested = SimpleNamespace(document=document, embedded_text=[])

    detected_pages: list[int] = []

    def fake_detect(p: Page, cfg: object = None, **_: object) -> LayoutResult:
        detected_pages.append(p.index)
        regions = (
            []
            if p.index == 0
            else [
                item.region.model_copy(update={"page_index": p.index})
                for item in page.regions
            ]
        )
        return LayoutResult(page_index=p.index, regions=regions, sources=("truth",))

    monkeypatch.setattr("torus.service.run.ingest", lambda *_args, **_kwargs: ingested)
    monkeypatch.setattr("torus.service.run.detect_layout", fake_detect)

    readers = FakeReaders(page, {"fake_a": "fam_a", "fake_b": "fam_b"})
    ctx = RunContext(
        config=_config(template),
        template=template,
        readers=readers,
        classifier=DisabledPageClassifier("other"),
        label_embedder=FakeLabelEmbedder(),
    )
    progress: list[str] = []

    report = run_files([path], ctx, progress=progress.append)

    assert report.files_ok == 1 and report.files_failed == 0
    field_value = report.results[0].rows[0]["mobile_no"]
    assert field_value.value is not None
    assert detected_pages == [1]
    assert any("FALLBACK_SCAN" in message for message in progress)


def test_calibrated_two_family_run_confirms_agreeing_values(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png
    ctx = _ctx(page, {"fake_a": "fam_a", "fake_b": "fam_b"}, calibrate=True)
    report = run_files([path], ctx)
    found = [fv for fv in report.results[0].rows[0].values() if fv.value]
    assert found
    assert {fv.status.value for fv in found} == {"confirmed"}


def test_single_family_cannot_confirm_critical_field(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png
    ctx = _ctx(page, {"only": "fam_a"}, calibrate=True)
    report = run_files([path], ctx)
    found = [fv for fv in report.results[0].rows[0].values() if fv.value]
    assert found
    assert all(fv.status.value != "confirmed" for fv in found)


def test_bad_file_is_reported_and_others_still_run(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png
    (path.parent / "broken.png").write_bytes(b"not an image")
    report = run_files(collect_inputs(path.parent), _ctx(page, {"fake_a": "fam_a"}))
    assert report.files_ok == 1 and report.files_failed == 1


def test_cli_run_without_readers_yields_all_not_found(
    tmp_path: Path,
    page_png: tuple[Path, SynthPage],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = page_png
    out = tmp_path / "cli.xlsx"
    config = load_config()
    disabled_readers = config.readers.model_copy(
        update={
            "readers": [
                reader.model_copy(update={"enabled": False})
                for reader in config.readers.readers
            ]
        }
    )
    config = config.model_copy(update={"readers": disabled_readers})
    monkeypatch.setattr("torus.config.load_config", lambda _config_dir=None: config)

    code = main(["run", str(path), "--template", "deb_v1", "--out", str(out)])

    assert code == 2
    assert not out.exists()
    captured = capsys.readouterr()
    assert "no enabled, ready text-capable readers" in captured.err
    assert "readers=none" in captured.out
    assert "field_localizer=" in captured.out


def test_cli_unknown_template_is_a_config_error(
    tmp_path: Path, page_png: tuple[Path, SynthPage]
) -> None:
    path, _ = page_png
    args = ["run", str(path), "--template", "nope", "--out", str(tmp_path / "x.xlsx")]
    assert main(args) == 2


def test_transcribed_values_skip_crops_and_all_reach_review(
    page_png: tuple[Path, SynthPage],
) -> None:
    """A field printed twice: one value in the cell, both in the note."""
    path, page = page_png
    entry = next(e for e in page.meta["fields"] if e["field_key"] == "mobile_no")
    tile = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)

    class TranscribingReaders(FakeReaders):
        def read(self, *args: object, **kwargs: object) -> Reading:
            raise AssertionError("a transcribed value has no crop to read")

        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(
            self, name: str, image: object, fields: object, **kwargs: object
        ) -> FieldLocalizationBatch:
            return FieldLocalizationBatch(
                fields=[
                    FieldLocalization(
                        field_key=entry["field_key"],
                        field_label="Label",
                        section_id=section,
                        page_index=0,
                        label_bbox=tile,
                        value_bbox=tile,
                        value=value,
                        method=TRANSCRIPTION_METHOD,
                    )
                    for section, value in (
                        ("home", "9876543210"),
                        ("work", "9123456780"),
                    )
                ]
            )

    readers = TranscribingReaders(page, {"local_vlm": "general_vlm"})
    report = run_files([path], _vision_ctx(page, readers))
    value = report.results[0].rows[0][entry["field_key"]]
    assert value.value == "9876543210"
    assert "9123456780" in (value.reason or "")
    assert value.status.value == "needs_review"
    assert "home" in (value.reason or "") and "work" in (value.reason or "")


def test_rebuild_from_saved_readings_equals_the_run(
    page_png: tuple[Path, SynthPage],
) -> None:
    from torus.core.models import TranscribedText
    from torus.readers.general_vlm.transcription import locate_texts
    from torus.service.readings import SavedReadings, rebuild

    path, page = page_png
    entry = next(e for e in page.meta["fields"] if e["field_key"] == "mobile_no")
    piece = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
    texts: list[TranscribedText] = []

    class TranscribingReaders(FakeReaders):
        def localize_fields(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("page reading should be preferred")

        def localize_page_fields(
            self, name: str, image: object, fields: Any, **kwargs: Any
        ) -> FieldLocalizationBatch:
            label = next(
                f.synonyms[0] if f.synonyms else f.excel_header
                for f in fields
                if f.key == entry["field_key"]
            )
            texts.extend(
                TranscribedText(section=s, label=label, value=v, piece=piece)
                for s, v in (("home", "9876543210"), ("work", " 9123456780 "))
            )
            return FieldLocalizationBatch(
                fields=locate_texts(texts, fields, page_index=kwargs["page_index"]),
                texts=texts,
            )

    saved: list[SavedReadings] = []
    ctx = _vision_ctx(page, TranscribingReaders(page, {"local_vlm": "general_vlm"}))
    ctx.on_readings = saved.append
    live = run_files([path], ctx).results[0]
    again = rebuild(saved[0], ctx.template, config_hash=ctx.config.config_hash)

    def shown(result: Any) -> list[dict[str, tuple[object, object]]]:
        return [{k: (v.value, v.status) for k, v in r.items()} for r in result.rows]

    assert any(value for value, _ in shown(live)[0].values())
    assert shown(again) == shown(live)
    assert again.unmatched == live.unmatched


def test_a_crashing_page_is_reported_and_the_other_pages_still_count(
    page_png: tuple[Path, SynthPage], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    import torus.service.run as run_module

    path, page = page_png
    first = Image.open(path).convert("RGB")
    both = tmp_path / "both.tiff"
    first.save(both, save_all=True, append_images=[first])
    observe = run_module._observe_page

    def crash_on_first(page_arg: Any, *args: Any, **kwargs: Any) -> Any:
        if page_arg.index == 0:
            raise IndexError("boom")
        return observe(page_arg, *args, **kwargs)

    monkeypatch.setattr(run_module, "_observe_page", crash_on_first)
    lines: list[str] = []
    report = run_files([both], _ctx(page, {"fake_a": "fam_a"}), progress=lines.append)
    assert report.files_ok == 1
    assert any(fv.value for row in report.results[0].rows for fv in row.values())
    assert any("page 1/2 FAILED (IndexError)" in line for line in lines)
    assert any("were not read: 1" in line for line in lines)


def test_page_wrongly_called_blank_is_read_but_only_for_review(
    page_png: tuple[Path, SynthPage],
) -> None:
    path, page = page_png
    ctx = _ctx(page, {"fake_a": "fam_a"})
    ctx.classifier = DisabledPageClassifier("blank")
    lines: list[str] = []
    row = run_files([path], ctx, progress=lines.append).results[0].rows[0]
    assert any("classified blank but has marks" in line for line in lines)
    assert all(fv.value is None for fv in row.values())
    noted = [fv for fv in row.values() if "NOT USED" in (fv.reason or "")]
    assert noted and all(fv.status.value == "needs_review" for fv in noted)


def test_scanned_empty_page_with_specks_is_skipped(
    page_png: tuple[Path, SynthPage], tmp_path: Path
) -> None:
    from PIL import ImageDraw

    _, page = page_png
    empty = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(empty)
    for x, y in ((200, 300), (900, 420), (500, 800), (300, 1300), (1000, 1500)):
        draw.ellipse((x, y, x + 12, y + 12), fill="black")
    path = tmp_path / "empty.png"
    empty.save(path)
    ctx = _ctx(page, {"fake_a": "fam_a"})
    ctx.classifier = DisabledPageClassifier("blank")
    lines: list[str] = []
    report = run_files([path], ctx, progress=lines.append)
    assert any("empty page (both checks); skipped" in line for line in lines)
    assert all(fv.value is None for fv in report.results[0].rows[0].values())
