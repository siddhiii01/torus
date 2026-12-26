"""Unit tests for the provider-neutral local VLM reader. No model is needed.

The HTTP client is exercised against a throwaway stdlib server on 127.0.0.1.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PIL import Image

from torus.config.loader import default_config_dir, load_readers
from torus.config.schemas import DeviceKind, FieldSpec, ReaderCaps, ReaderSpec
from torus.core.errors import ReaderError
from torus.core.models import (
    BBox,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
    ReadHint,
    Region,
)
from torus.core.types import Charset, FieldType, RegionKind
from torus.readers.general_vlm.client import (
    Completion,
    LogprobChatClient,
    parse_completion,
)
from torus.readers.general_vlm.prompt import (
    build_messages,
    build_structured_messages,
)
from torus.readers.load import instantiate_reader
from torus.readers.runner import ReaderRunner
from torus.service.run import RunnerReaders


def _spec(model: str | None = None, module: str = "local_vlm") -> ReaderSpec:
    return ReaderSpec(
        name="local_vlm",
        family="general_vlm",
        enabled=True,
        min_vram_gb=0,
        min_ram_gb=0,
        device=DeviceKind.CPU,
        capabilities=ReaderCaps(printed=True, handwriting=True),
        model=model,
        version="t1",
        module=f"torus.readers.general_vlm.{module}",
    )


def _region(x0: float = 0.0, x1: float = 1.0) -> Region:
    return Region(
        id="r1",
        page_index=2,
        bbox=BBox(x0=x0, y0=0.0, x1=x1, y1=1.0),
        kind=RegionKind.FIELD_VALUE,
    )


def _reply(text: str, logprobs: list[Any] | None) -> str:
    choice: dict[str, Any] = {"message": {"role": "assistant", "content": text}}
    if logprobs is not None:
        choice["logprobs"] = {
            "content": [{"token": "t", "logprob": v} for v in logprobs]
        }
    return json.dumps({"choices": [choice]})


# --- prompt -----------------------------------------------------------------


def test_prompt_carries_hint_constraints_only() -> None:
    hint = ReadHint(
        charset=Charset.DIGITS, script="latin", language="en", expected_length=10
    )
    user = build_messages(hint)[-1]["content"]
    for needle in ("digits 0-9 only", "Script: latin", "Language: en", "exactly 10"):
        assert needle in user


def test_prompt_open_hint_has_no_constraint_block() -> None:
    assert "constraints" not in build_messages(ReadHint())[-1]["content"]


def test_prompt_length_bounds_when_no_exact_length() -> None:
    user = build_messages(ReadHint(min_length=3, max_length=8))[-1]["content"]
    assert "Minimum length: 3" in user and "Maximum length: 8" in user


def test_structured_prompt_requires_null_for_illegible_text() -> None:
    messages = build_structured_messages(ReadHint(charset=Charset.DIGITS))
    assert '"text": null' in messages[-1]["content"]
    assert "null" in messages[0]["content"]
    assert "digits 0-9 only" in messages[-1]["content"]


# --- log-prob parsing ---------------------------------------------------------


def test_sequence_prob_is_exp_of_summed_logprobs() -> None:
    result = parse_completion(_reply("482913", [-0.1, -0.2, -0.05]))
    assert result.text == "482913"
    assert result.sequence_prob == pytest.approx(math.exp(-0.35))
    assert result.token_count == 3


@pytest.mark.parametrize(
    "logprobs", [None, [], [-0.1, None], [-0.1, "x"], [True], [0.5]]
)
def test_no_score_without_usable_logprobs(logprobs: list[Any] | None) -> None:
    assert parse_completion(_reply("abc", logprobs)).sequence_prob is None


@pytest.mark.parametrize("raw", ["not json", "{}", '{"choices": []}'])
def test_malformed_reply_is_a_reader_error(raw: str) -> None:
    with pytest.raises(ReaderError):
        parse_completion(raw)


# --- reader with a fake client --------------------------------------------------


class _FakeClient:
    def __init__(self, completion: Completion | Exception) -> None:
        self._completion = completion
        self.calls: list[tuple[Any, Image.Image]] = []
        self.schemas: list[dict[str, Any]] = []

    def complete(self, messages: Any, *, image: Image.Image) -> Completion:
        self.calls.append((messages, image))
        if isinstance(self._completion, Exception):
            raise self._completion
        return self._completion

    def complete_structured(
        self,
        messages: Any,
        *,
        image: Image.Image,
        schema: dict[str, Any],
    ) -> Completion:
        self.schemas.append(schema)
        return self.complete(messages, image=image)


def _reader(client: _FakeClient, model: str | None = None) -> Any:
    from torus.readers.general_vlm.local_vlm import create_reader

    return create_reader(device="cpu", spec=_spec(model), client=client)


def test_reader_crops_region_and_returns_real_score() -> None:
    client = _FakeClient(
        Completion('{"text":"  A12  "}', sequence_prob=0.8, token_count=2)
    )
    page = Image.new("RGB", (200, 100), "white")
    reader = _reader(client)
    reading = reader.read(page, _region(0.5, 1.0), ReadHint())
    assert reading.text == "A12"  # whitespace only; no content rewriting
    assert reading.raw_score == 0.8
    assert reading.char_confidences is None
    assert (reading.reader_name, reading.reader_version) == ("local_vlm", "t1")
    assert reading.error is None and reading.region_id == "r1"
    assert client.calls[0][1].size == (100, 100)
    assert client.schemas[0]["required"] == ["text"]
    assert reader.timeout_s <= 14400.0


def test_reader_without_server_score_leaves_score_none() -> None:
    reading = _reader(_FakeClient(Completion('{"text":"x"}'))).read(
        Image.new("RGB", (10, 10)), _region(), ReadHint()
    )
    assert reading.text == "x" and reading.raw_score is None


def test_reader_pads_rectangular_crop_without_stretching() -> None:
    image = Image.new("RGB", (200, 100), "white")
    image.paste("black", (0, 0, 200, 25))
    region = Region(
        id="rect",
        page_index=0,
        bbox=BBox(x0=0.0, y0=0.0, x1=1.0, y1=0.25),
        kind=RegionKind.FIELD_VALUE,
    )
    client = _FakeClient(Completion('{"text":"A"}'))

    _reader(client).read(image, region, ReadHint())

    crop = client.calls[0][1]
    assert crop.size == (200, 200)
    assert crop.getpixel((100, 87)) == (0, 0, 0)
    assert crop.getpixel((100, 20)) == (255, 255, 255)
    assert crop.info["_torus_image_transforms"][-1] == "pad_to_square:white"


def test_reader_null_transcription_is_an_empty_non_error() -> None:
    reading = _reader(_FakeClient(Completion('{"text":null}'))).read(
        Image.new("RGB", (10, 10)), _region(), ReadHint()
    )
    assert reading.text == ""
    assert reading.error is None


def test_reader_rejects_non_json_transcription() -> None:
    reading = _reader(_FakeClient(Completion("not JSON"))).read(
        Image.new("RGB", (10, 10)), _region(), ReadHint()
    )
    assert reading.text == ""
    assert reading.error == "local VLM transcription was not valid JSON"


def test_reader_selects_precomputed_candidates_and_caches() -> None:
    response = json.dumps({"selected_candidate_ids": ["candidate-a"]})
    client = _FakeClient(Completion(response))
    reader = _reader(client, model="gemma4:26b")
    candidate = FieldLocalizationCandidate(
        candidate_id="candidate-a",
        field_key="mobile_no",
        field_label="Mobile No",
        page_index=0,
        label_bbox=BBox(x0=0.1, y0=0.2, x1=0.25, y1=0.24),
        value_bbox=BBox(x0=0.3, y0=0.2, x1=0.7, y1=0.25),
        value="synthetic digits",
        word_match_method="matched_exact",
        word_match_score=1.0,
        open_cv_agreement=True,
    )
    image = Image.new("RGB", (200, 100), "white")

    first = reader.localize_fields(
        image, [candidate], page_index=0, config_hash="cfg-a"
    )
    cached = reader.localize_fields(
        image, [candidate], page_index=0, config_hash="cfg-a"
    )

    assert first.fields[0].value == "synthetic digits"
    assert first.fields[0].section_id == "unknown"
    assert first.fields[0].method == "hybrid_word_vlm"
    assert first.fields[0].model_confidence is None
    assert first.cache_hit is False and cached.cache_hit is True
    assert len(client.calls) == 1


def test_reader_proposes_page_boxes_with_gemma() -> None:
    field = FieldSpec(
        key="mobile_no",
        excel_header="Mobile Number",
        description="Synthetic phone field.",
        type=FieldType.PHONE_IN,
        charset=Charset.DIGITS,
        synonyms=["Mobile No"],
    )
    response = {
        "fields": [
            {
                "field_key": "mobile_no",
                "field_label": "Mobile No",
                "section_id": "contact_details",
                "label_bbox": {
                    "x0": 100,
                    "y0": 200,
                    "x1": 250,
                    "y1": 240,
                },
                "value_bbox": {
                    "x0": 300,
                    "y0": 200,
                    "x1": 700,
                    "y1": 250,
                },
            }
        ]
    }
    client = _FakeClient(Completion(json.dumps(response)))
    reader = _reader(client, model="gemma4:26b")

    result = reader.localize_page_fields(
        Image.new("RGB", (200, 100), "white"),
        [field],
        page_index=0,
        config_hash="cfg",
    )

    assert result.fields[0].method == "gemma_page_vlm"
    assert client.schemas[0]["properties"]["fields"]["items"]["properties"][
        "field_key"
    ]["enum"] == ["mobile_no"]
    assert len(client.calls) == 1


def test_local_vlm_reader_defaults_to_ollama_native_chat_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORUS_LLM_URL", "http://localhost:11434")
    monkeypatch.delenv("TORUS_OLLAMA_PATH", raising=False)
    monkeypatch.delenv("TORUS_VLM_TIMEOUT_S", raising=False)

    reader = instantiate_reader(_spec(), device=DeviceKind.CPU)
    client = reader._require_client()  # type: ignore[attr-defined]

    assert client.model == "gemma4:26b"
    assert client.path == "/api/chat"
    assert reader.localization_timeout_s == 14405.0  # type: ignore[attr-defined]


def test_localization_wait_exceeds_reader_http_timeout() -> None:
    class SlowLocalizer:
        localization_timeout_s = 0.1

        def localize_fields(self, *args: Any, **kwargs: Any) -> FieldLocalizationBatch:
            _ = args, kwargs
            time.sleep(0.03)
            return FieldLocalizationBatch()

    reader = SlowLocalizer()
    runner = cast(
        ReaderRunner,
        SimpleNamespace(
            timeout_s=0.005,
            registry=SimpleNamespace(get=lambda _name: reader),
        ),
    )
    adapter = RunnerReaders(runner)

    result = adapter.localize_fields(
        "local_vlm",
        Image.new("RGB", (10, 10), "white"),
        [],
        page_index=0,
        config_hash="synthetic",
        padding_fraction=0.04,
    )

    assert result is not None
    assert result.fields == []


def test_reader_failure_is_a_soft_error() -> None:
    client = _FakeClient(ReaderError("server down"))
    reading = _reader(client).read(Image.new("RGB", (10, 10)), _region(), ReadHint())
    assert reading.text == "" and reading.raw_score is None
    assert reading.error == "server down"


def test_reader_non_image_is_a_soft_error() -> None:
    reading = _reader(_FakeClient(Completion("x"))).read(
        object(), _region(), ReadHint()
    )
    assert reading.error is not None and reading.text == ""


def test_missing_server_url_is_a_soft_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORUS_LLM_URL", raising=False)
    reader = instantiate_reader(_spec(), device=DeviceKind.CPU)
    reading = reader.read(Image.new("RGB", (10, 10)), _region(), ReadHint())
    assert reading.error is not None and "TORUS_LLM_URL" in reading.error


def test_local_vlm_reader_uses_configured_model_tag() -> None:
    reader = instantiate_reader(_spec("custom-tag"), device=DeviceKind.CPU)
    assert reader.model_id == "custom-tag"  # type: ignore[attr-defined]


def test_non_local_server_is_refused() -> None:
    with pytest.raises(ReaderError, match="not loopback"):
        LogprobChatClient("http://example.com:8000", model="m")


# --- real HTTP client against a local stub server --------------------------------


class _Stub(BaseHTTPRequestHandler):
    reject_logprobs = False
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(body)
        if type(self).reject_logprobs and body.get("logprobs"):
            self.send_response(400)
            self.end_headers()
            return
        payload = _reply("77", [-0.1, -0.1] if body.get("logprobs") else None)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())

    def log_message(self, *args: Any) -> None:  # silence test output
        pass


@pytest.fixture
def stub_url() -> Iterator[str]:
    _Stub.seen = []
    _Stub.reject_logprobs = False
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_client_requests_logprobs_and_sends_image(stub_url: str) -> None:
    client = LogprobChatClient(stub_url, model="m")
    result = client.complete(build_messages(ReadHint()), image=Image.new("RGB", (8, 8)))
    sent = _Stub.seen[0]
    assert sent["logprobs"] is True and sent["temperature"] == 0.0
    parts = sent["messages"][-1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert result.text == "77"
    assert result.sequence_prob == pytest.approx(math.exp(-0.2))


def test_client_retries_without_logprobs_when_rejected(stub_url: str) -> None:
    _Stub.reject_logprobs = True
    client = LogprobChatClient(stub_url, model="m")
    result = client.complete(build_messages(ReadHint()), image=Image.new("RGB", (8, 8)))
    assert [("logprobs" in b) for b in _Stub.seen] == [True, False]
    assert result.text == "77" and result.sequence_prob is None


# --- config ----------------------------------------------------------------------


def test_shipped_config_registers_the_primary_local_vlm() -> None:
    cfg = load_readers(default_config_dir() / "readers.yaml")
    by_name = {r.name: r for r in cfg.readers}
    spec = by_name["local_vlm"]
    assert spec.enabled is True
    assert spec.model == "gemma4:26b"
    assert spec.module == "torus.readers.general_vlm.local_vlm"
    assert spec.capabilities.per_char_confidence is False


def test_page_request_gets_its_own_token_budget_and_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.readers.general_vlm.local_vlm import (
        DEFAULT_NUM_CTX,
        DEFAULT_NUM_PREDICT,
        DEFAULT_PAGE_NUM_PREDICT,
        LocalVlmReader,
    )

    monkeypatch.setenv("TORUS_LLM_URL", "http://localhost:11434")
    monkeypatch.delenv("TORUS_VLM_NUM_PREDICT", raising=False)
    monkeypatch.delenv("TORUS_VLM_PAGE_NUM_PREDICT", raising=False)
    monkeypatch.delenv("TORUS_OLLAMA_NUM_CTX", raising=False)
    reader = LocalVlmReader()

    crop_client = reader._require_client()
    page_client = reader._require_page_client()

    assert crop_client is not page_client
    assert crop_client._num_predict == DEFAULT_NUM_PREDICT
    assert page_client._num_predict == DEFAULT_PAGE_NUM_PREDICT
    assert page_client._num_ctx == DEFAULT_NUM_CTX


def test_page_localization_downscales_large_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    seen: list[tuple[int, int]] = []

    class _Client:
        def complete_structured(
            self, messages: Any, *, image: Image.Image | None, schema: Any
        ) -> Completion:
            assert image is not None
            seen.append(image.size)
            return Completion('{"fields":[]}')

    monkeypatch.setenv("TORUS_VLM_PAGE_MAX_SIDE", "1000")
    field = FieldSpec(
        key="mobile_no",
        excel_header="Mobile",
        description="Synthetic phone field.",
        type=FieldType.PHONE_IN,
        charset=Charset.DIGITS,
    )
    reader = LocalVlmReader(client=cast(Any, _Client()))

    reader.localize_page_fields(
        Image.new("RGB", (2480, 3508), "white"),
        [field],
        page_index=0,
        config_hash="cfg",
    )

    assert max(seen[0]) == 1000


def _phone_field(key: str) -> FieldSpec:
    return FieldSpec(
        key=key,
        excel_header=key,
        description="Synthetic phone field.",
        type=FieldType.PHONE_IN,
        charset=Charset.DIGITS,
    )


def _page_answer(keys: list[str]) -> str:
    return json.dumps(
        {
            "fields": [
                {
                    "field_key": key,
                    "field_label": key,
                    "section_id": "synthetic",
                    "value": "0000",
                    "label_bbox": {"x0": 100, "y0": 100, "x1": 200, "y1": 150},
                    "value_bbox": {"x0": 300, "y0": 100, "x1": 600, "y1": 150},
                }
                for key in keys
            ]
        }
    )


def test_page_localization_is_split_into_field_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    calls: list[list[str]] = []

    class _Client:
        def complete_structured(
            self, messages: Any, *, image: Image.Image | None, schema: Any
        ) -> Completion:
            keys = schema["properties"]["fields"]["items"]["properties"]["field_key"][
                "enum"
            ]
            calls.append(keys)
            return Completion(_page_answer(keys))

    monkeypatch.setenv("TORUS_VLM_PAGE_FIELD_BATCH", "2")
    fields = [_phone_field(f"f{i}") for i in range(5)]
    reader = LocalVlmReader(client=cast(Any, _Client()))

    result = reader.localize_page_fields(
        Image.new("RGB", (200, 200), "white"), fields, page_index=0, config_hash="c"
    )

    assert [len(keys) for keys in calls] == [2, 2, 1]
    assert [item.field_key for item in result.fields] == [f"f{i}" for i in range(5)]
    assert reader.page_localization_timeout_s(5) == 9 * reader.localization_timeout_s


def test_one_failed_batch_keeps_the_other_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    class _Client:
        def complete_structured(
            self, messages: Any, *, image: Image.Image | None, schema: Any
        ) -> Completion:
            keys = schema["properties"]["fields"]["items"]["properties"]["field_key"][
                "enum"
            ]
            if "f0" in keys:
                raise ReaderError("local document VLM request failed: timeout")
            return Completion(_page_answer(keys))

    monkeypatch.setenv("TORUS_VLM_PAGE_FIELD_BATCH", "2")
    fields = [_phone_field(f"f{i}") for i in range(4)]
    reader = LocalVlmReader(client=cast(Any, _Client()))

    result = reader.localize_page_fields(
        Image.new("RGB", (200, 200), "white"), fields, page_index=0, config_hash="c"
    )

    # [f0, f1] fails, is retried as [f0] (fails again) and [f1] (succeeds).
    assert [item.field_key for item in result.fields] == ["f1", "f2", "f3"]
    assert result.rejection_counts == {"request_failed": 1}


def test_all_batches_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    class _Client:
        def complete_structured(self, *args: Any, **kwargs: Any) -> Completion:
            raise ReaderError("local document VLM request failed: timeout")

    monkeypatch.setenv("TORUS_VLM_PAGE_FIELD_BATCH", "2")
    reader = LocalVlmReader(client=cast(Any, _Client()))

    with pytest.raises(ReaderError):
        reader.localize_page_fields(
            Image.new("RGB", (200, 200), "white"),
            [_phone_field("f0"), _phone_field("f1"), _phone_field("f2")],
            page_index=0,
            config_hash="c",
        )


def test_thinking_is_off_by_default_and_can_be_turned_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    monkeypatch.setenv("TORUS_LLM_URL", "http://localhost:11434")
    monkeypatch.delenv("TORUS_OLLAMA_THINK", raising=False)
    assert LocalVlmReader()._require_page_client()._think is False
    assert LocalVlmReader()._require_client()._think is False
    monkeypatch.setenv("TORUS_OLLAMA_THINK", "true")
    assert LocalVlmReader()._require_page_client()._think is True


def test_each_page_batch_reports_its_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    from torus.readers.general_vlm.local_vlm import LocalVlmReader

    class _Client:
        def complete_structured(
            self, messages: Any, *, image: Image.Image | None, schema: Any
        ) -> Completion:
            keys = schema["properties"]["fields"]["items"]["properties"]["field_key"][
                "enum"
            ]
            if "f0" in keys:
                raise ReaderError("local document VLM request failed: timeout")
            return Completion(_page_answer(keys))

    monkeypatch.setenv("TORUS_VLM_PAGE_FIELD_BATCH", "2")
    lines: list[str] = []
    reader = LocalVlmReader(client=cast(Any, _Client()))

    reader.localize_page_fields(
        Image.new("RGB", (200, 200), "white"),
        [_phone_field(f"f{i}") for i in range(4)],
        page_index=0,
        config_hash="c",
        progress=lines.append,
    )

    text = "\n".join(lines)
    assert "batch 1/2 (2 fields): FAILED" in text
    assert "retrying as two smaller batches" in text
    assert "retry of batch 1/2 (1 fields): ok" in text
    assert "batch 2/2 (2 fields): ok" in text
    assert "0000" not in text  # progress lines never carry values
