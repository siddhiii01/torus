"""Fewer and bounded requests must not change what is read."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, cast

import pytest
from PIL import Image, ImageDraw

from torus.config import load_config
from torus.config.loader import _apply_local_overrides
from torus.config.schemas import (
    FieldSpec,
    LocalOverrides,
    ReadersConfig,
    VisionLocalizationConfig,
)
from torus.core import remote_llm
from torus.core.errors import ConfigError
from torus.core.types import FieldType
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.readers.timeout import run_with_timeout

CITY = FieldSpec(key="city", excel_header="City", description="d", type=FieldType.TEXT)


class _Client:
    """Answers with the darkness of the piece, so order mistakes are visible."""

    def __init__(self) -> None:
        self.images: list[int] = []
        self.running = self.most = 0
        self._lock = threading.Lock()

    def complete_structured(self, *args: Any, **kwargs: Any) -> Completion:
        with self._lock:
            self.running += 1
            self.most = max(self.most, self.running)
            self.images.append(1 + len(kwargs.get("more_images", ())))
        level = kwargs["image"].convert("L").getextrema()[0]
        time.sleep(0.05 if level < 40 else 0.01)  # the first piece ends last
        with self._lock:
            self.running -= 1
        item = {"section": "", "label": "City", "value": f"TOWN {level}"}
        return Completion(json.dumps({"items": [item]}))


def _page(*bands: int | None) -> Image.Image:
    page = Image.new("RGB", (400, 100 * len(bands)), "white")
    for row, level in enumerate(bands):
        if level is not None:
            box = (50, 100 * row + 40, 350, 100 * row + 60)
            ImageDraw.Draw(page).rectangle(box, fill=(level,) * 3)
    return page


def _read(page: Image.Image, **config: Any) -> tuple[_Client, Any]:
    client = _Client()
    settings = VisionLocalizationConfig(
        mode="transcribe",
        cut="strips",
        tile_rows=page.height // 100,
        tile_overlap=0.0,
        **config,
    )
    reader = LocalVlmReader(client=cast(Any, client))
    batch = reader.transcribe_page_fields(page, [CITY], settings, page_index=0)
    return client, batch


def test_pieces_without_ink_are_not_sent() -> None:
    page = _page(10, None, 20, None)
    client, batch = _read(page, skip_empty_pieces=True)
    assert batch.requests == len(client.images) == 2
    assert [t.value for t in batch.texts] == ["TOWN 10", "TOWN 20"]
    assert _read(page)[1].requests == 4  # off unless configured


def test_one_small_written_mark_is_enough_to_send_a_piece() -> None:
    page = Image.new("RGB", (2400, 900), "white")
    ImageDraw.Draw(page).line((1000, 400, 1060, 460), fill="black", width=5)
    settings = VisionLocalizationConfig(
        mode="transcribe", cut="strips", tile_rows=1, skip_empty_pieces=True
    )
    reader = LocalVlmReader(client=cast(Any, _Client()))
    batch = reader.transcribe_page_fields(page, [CITY], settings, page_index=0)
    assert batch.requests == 1


def test_parallel_requests_keep_page_order() -> None:
    page = _page(10, 50, 90, 130)
    one, serial = _read(page)
    many, parallel = _read(page, max_concurrent_requests=4)
    assert one.most == 1 and many.most > 1
    assert [t.value for t in parallel.texts] == [t.value for t in serial.texts]
    assert parallel.fields == serial.fields


@pytest.mark.parametrize(
    ("policy", "images"), [("always", 3), ("never", 1), ("dense", 3)]
)
def test_close_up_policy(policy: str, images: int) -> None:
    client, _ = _read(_page(10), close_ups=policy)
    assert client.images == [images]
    if policy == "dense":
        client, _ = _read(_page(10), close_ups="dense", dense_ink_min=0.9)
        assert client.images == [1]


def test_a_poor_page_can_be_read_twice() -> None:
    client = _Client()
    settings = VisionLocalizationConfig(mode="transcribe", cut="strips", tile_rows=1)
    reader = LocalVlmReader(client=cast(Any, client))
    batch = reader.transcribe_page_fields(
        _page(10), [CITY], settings, page_index=0, reread=True
    )
    assert batch.requests == 2 and len(batch.fields) == 1  # same answer, once


def test_a_stuck_call_is_left_behind_at_the_deadline() -> None:
    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        run_with_timeout(lambda: time.sleep(3), timeout_s=0.1)
    assert time.perf_counter() - started < 1.5
    with pytest.raises(KeyError):
        run_with_timeout(lambda: {}["missing"], timeout_s=1.0)


class _Trickle:
    def read1(self, _size: int) -> bytes:
        time.sleep(0.02)
        return b"x"


def test_a_trickling_reply_cannot_outlast_the_limit() -> None:
    with pytest.raises(TimeoutError):
        remote_llm._read_all(_Trickle(), time.perf_counter() + 0.1)


def test_remote_timeout_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(remote_llm.TIMEOUT_ENV, raising=False)
    assert remote_llm._timeout_limit() == remote_llm.DEFAULT_TIMEOUT_S
    for bad in ("0", "-1", "soon", "inf"):
        monkeypatch.setenv(remote_llm.TIMEOUT_ENV, bad)
        with pytest.raises(ConfigError):
            remote_llm._timeout_limit()


def test_local_overrides_keep_the_other_reader_settings() -> None:
    config = load_config().readers
    changed = ReadersConfig(readers=config.readers, timeout_s=77.0, batch_size=3)
    result = _apply_local_overrides(
        changed, LocalOverrides(readers={"local_vlm": True})
    )
    assert (result.timeout_s, result.batch_size) == (77.0, 3)
