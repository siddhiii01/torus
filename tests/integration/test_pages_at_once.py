"""Pages sent to the model side by side give the same result as one by one."""

from __future__ import annotations

import time
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest
from PIL import Image
from tests.fixtures.synth import SynthPage
from tests.integration.test_run_end_to_end import (  # noqa: F401
    FakeReaders,
    _vision_ctx,
    page_png,
)

from torus.core.errors import ReaderError
from torus.core.models import (
    BBox,
    FieldLocalizationBatch,
    Page,
    TranscribedText,
)
from torus.readers.general_vlm.transcription import locate_texts
from torus.service import run
from torus.service.readings import SavedReadings
from torus.service.run import run_files

PAGES = 5


@pytest.fixture(autouse=True)
def _no_cleaning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cleaning has its own tests and takes seconds a page."""
    monkeypatch.setattr(run, "_page_cleaner", lambda _config: lambda page: None)


class Readers(FakeReaders):
    """Every page has its own number; later pages answer sooner."""

    fails_when_busy = False
    always_fails = False
    all_together = False

    def __init__(self, page: SynthPage) -> None:
        super().__init__(page, {"local_vlm": "general_vlm"})
        self.lock = Lock()
        self.active = self.most = 0
        self.calls: list[int] = []
        self.everyone = Barrier(PAGES)

    def localize_fields(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("page reading should be preferred")

    def localize_page_fields(self, name, image, fields, **kwargs):  # type: ignore[no-untyped-def]
        index = kwargs["page_index"]
        with self.lock:
            self.calls.append(index)
            self.active += 1
            self.most = max(self.most, self.active)
        if self.all_together:
            self.everyone.wait(timeout=30)  # fails unless all pages are here
        time.sleep(0.3 if index == 0 else 0.15 - 0.02 * index)
        with self.lock:
            self.active -= 1
        busy = self.fails_when_busy and self.calls.count(index) == 1 and index == 1
        if busy or self.always_fails:
            raise ReaderError("synthetic")
        spec = next(f for f in fields if f.key == "mobile_no")
        text = TranscribedText(
            label=spec.synonyms[0] if spec.synonyms else spec.excel_header,
            value=f"987654321{index}",
            piece=BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
            model_confidence=0.9,
        )
        return FieldLocalizationBatch(
            fields=locate_texts([text], fields, page_index=index), texts=[text]
        )


def _run(
    source: Path, page: SynthPage, folder: Path, at_once: int, **how: bool
) -> tuple[Readers, SavedReadings | None, object, list[list[int]]]:
    path = folder / "five.pdf"
    with Image.open(source) as image:
        sheet = image.convert("RGB")
    sheet.save(path, save_all=True, append_images=[sheet] * (PAGES - 1))
    readers = Readers(page)
    for key, value in how.items():
        setattr(readers, key, value)
    ctx = _vision_ctx(page, readers)
    pipeline = ctx.config.pipeline.model_copy(update={"pages_at_once": at_once})
    ctx.config = ctx.config.model_copy(update={"pipeline": pipeline})
    saved: list[SavedReadings] = []
    steps: list[list[int]] = []
    ctx.on_readings = saved.append
    ctx.on_progress = lambda now: steps.append([p.index for p in now.pages])
    result = run_files([path], ctx).results[0]
    rows = [
        {k: (v.value, v.status, v.reason_codes) for k, v in row.items()}
        if all(hasattr(v, "reason_codes") for v in row.values())
        else {k: (v.value, v.status) for k, v in row.items()}
        for row in result.rows
    ]
    return readers, saved[0] if saved else None, rows, steps


def test_the_result_does_not_depend_on_how_many_pages_are_read_at_once(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
) -> None:
    source, page = page_png
    one, alone, rows, _ = _run(source, page, tmp_path, 1)
    three, together, same_rows, steps = _run(source, page, tmp_path, 3)
    assert one.most == 1 and one.calls == [0, 1, 2, 3, 4]
    assert 2 <= three.most <= 3  # side by side, never more than the setting
    assert sorted(three.calls) == [0, 1, 2, 3, 4]  # every page once
    assert alone is not None and together is not None
    assert together.pages == alone.pages and together.owners == alone.owners
    assert same_rows == rows and rows
    # A stopped run keeps whole pages, in page order.
    assert steps == [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4]]


def test_without_a_limit_no_page_waits_for_another(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
) -> None:
    source, page = page_png
    _, alone, rows, _ = _run(source, page, tmp_path, 1)
    readers, saved, same_rows, steps = _run(
        source, page, tmp_path, 0, all_together=True
    )
    assert readers.most == PAGES and sorted(readers.calls) == [0, 1, 2, 3, 4]
    assert saved is not None and alone is not None
    assert saved.pages == alone.pages and same_rows == rows
    assert steps[-1] == [0, 1, 2, 3, 4]


def test_a_clean_page_does_not_wait_for_the_page_before_it(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, page = page_png
    last_was_read = Event()
    in_time: list[bool] = []

    def clean(one: Page) -> None:
        if one.index == 0:  # page 1 is clean only after page 5 was read
            in_time.append(last_was_read.wait(timeout=30))

    read = Readers.localize_page_fields

    def reading(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        batch = read(self, *args, **kwargs)
        if kwargs["page_index"] == PAGES - 1:
            last_was_read.set()
        return batch

    monkeypatch.setattr(run, "_page_cleaner", lambda _config: clean)
    monkeypatch.setattr(Readers, "localize_page_fields", reading)
    readers, saved, _, _ = _run(source, page, tmp_path, 0)
    assert in_time == [True] and readers.calls[-1] == 0
    assert saved is not None and [p.index for p in saved.pages] == [0, 1, 2, 3, 4]


def test_a_cleaning_error_stops_the_file_and_sends_no_more_pages(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, page = page_png

    def clean(one: Page) -> None:
        if one.index == 0:
            raise ValueError("synthetic")
        time.sleep(1.0)

    made: list[Readers] = []
    start = Readers.__init__
    monkeypatch.setattr(
        Readers, "__init__", lambda self, p: (made.append(self), start(self, p))[1]
    )
    monkeypatch.setattr(run, "_page_cleaner", lambda _config: clean)
    with pytest.raises(ValueError, match="synthetic"):
        _run(source, page, tmp_path, 0)
    assert made[0].calls == []


def test_a_page_that_failed_under_load_is_read_again_alone(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
) -> None:
    source, page = page_png
    _, alone, rows, _ = _run(source, page, tmp_path, 1)
    readers, saved, same_rows, _ = _run(source, page, tmp_path, 3, fails_when_busy=True)
    assert readers.calls.count(1) == 2 and readers.calls[-1] == 1
    assert saved is not None and alone is not None
    assert saved.pages == alone.pages and same_rows == rows


def test_a_server_that_is_down_is_not_asked_twice(
    page_png: tuple[Path, SynthPage],  # noqa: F811
    tmp_path: Path,
) -> None:
    source, page = page_png
    readers, _, _, _ = _run(source, page, tmp_path, 3, always_fails=True)
    assert sorted(readers.calls) == [0, 1, 2, 3, 4]
