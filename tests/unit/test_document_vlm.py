"""Unit tests for document-VLM helpers and local-server reader (no real models)."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from PIL import Image

from torus.config.schemas import DeviceKind, ReaderCaps, ReadersConfig, ReaderSpec
from torus.core.errors import ReaderError
from torus.core.models import BBox, ReadHint, Region
from torus.core.types import Charset, RegionKind
from torus.doctor.extras import FAMILY_EXTRA, ExtraStatus, family_extra_installed
from torus.readers.document_vlm._factory import make_create_reader
from torus.readers.document_vlm.common import (
    build_ocr_messages,
    normalise_ocr_text,
    parse_layout_blocks,
)
from torus.readers.document_vlm.local_client import (
    LocalDocumentVlmClient,
    VlmCompletion,
    assert_local_url,
    parse_completion,
)
from torus.readers.document_vlm.local_server import LocalServerDocumentVlmReader
from torus.readers.load import instantiate_reader
from torus.readers.registry import ReaderRegistry


def _region(
    *,
    rid: str = "r1",
    bbox: BBox | None = None,
    kind: RegionKind = RegionKind.FIELD_VALUE,
) -> Region:
    return Region(
        id=rid,
        page_index=0,
        bbox=bbox or BBox(x0=0.1, y0=0.1, x1=0.5, y1=0.3),
        kind=kind,
    )


def test_document_vlm_family_needs_no_extra() -> None:
    assert FAMILY_EXTRA.get("document_vlm") is None
    ok, reason = family_extra_installed(
        "document_vlm",
        {"vlm": ExtraStatus(name="vlm", installed=False, missing_modules=("torch",))},
    )
    assert ok is True
    assert reason is None


def test_hint_prompt_includes_charset_and_length() -> None:
    msgs = build_ocr_messages(
        ReadHint(charset=Charset.DIGITS, expected_length=6, script="latin")
    )
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "digits" in user.lower()
    assert "6" in user
    assert "latin" in user.lower()


def test_normalise_strips_fence_and_json_text() -> None:
    assert normalise_ocr_text("```text\nABC\n```") == "ABC"
    assert normalise_ocr_text('{"text": "PIN-12"}') == "PIN-12"


def test_parse_layout_blocks_normalised_boxes() -> None:
    raw = json.dumps(
        {
            "blocks": [
                {"text": "A", "bbox": [0.0, 0.0, 0.2, 0.1]},
                {"text": "B", "x0": 0.2, "y0": 0.0, "x1": 0.4, "y1": 0.1},
            ]
        }
    )
    blocks = parse_layout_blocks(raw)
    assert blocks is not None
    assert len(blocks) == 2
    assert blocks[0].text == "A"
    assert blocks[0].bbox is not None
    assert blocks[1].bbox is not None


def test_parse_layout_rejects_invented_out_of_range_boxes() -> None:
    raw = json.dumps({"blocks": [{"text": "X", "bbox": [0.0, 0.0, 2.0, 1.0]}]})
    blocks = parse_layout_blocks(raw)
    assert blocks is not None
    assert blocks[0].bbox is None


def test_assert_local_url_rejects_public_host() -> None:
    from torus.core.errors import ReaderError

    with pytest.raises(ReaderError, match="not loopback"):
        assert_local_url("https://example.com")


def test_parse_completion_logprobs_mean_probability() -> None:
    # Two tokens with logprob ln(0.5) → mean probability 0.5.
    lp = math.log(0.5)
    raw = json.dumps(
        {
            "choices": [
                {
                    "message": {"content": "OK"},
                    "logprobs": {
                        "content": [
                            {"token": "O", "logprob": lp},
                            {"token": "K", "logprob": lp},
                        ]
                    },
                }
            ]
        }
    )
    result = parse_completion(raw, openai_style=True)
    assert result.text == "OK"
    assert result.raw_score == pytest.approx(0.5)


def test_parse_completion_without_logprobs_score_is_none() -> None:
    raw = json.dumps({"choices": [{"message": {"content": "plain"}}]})
    result = parse_completion(raw, openai_style=True)
    assert result.text == "plain"
    assert result.raw_score is None


def test_reader_soft_fails_when_endpoint_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TORUS_LLM_URL", raising=False)
    reader = LocalServerDocumentVlmReader(
        device="cpu",
        spec=ReaderSpec(
            name="doc_vlm",
            family="document_vlm",
            enabled=True,
            min_vram_gb=0,
            min_ram_gb=0,
            device=DeviceKind.CPU,
            capabilities=ReaderCaps(printed=True, layout=True),
            module="torus.readers.document_vlm.local_server",
        ),
        model="some-ocr",
    )
    reading = reader.read(
        Image.new("RGB", (32, 16), (255, 255, 255)), _region(), ReadHint()
    )
    assert reading.error is not None
    assert "TORUS_LLM_URL" in reading.error
    assert reading.text == ""
    assert reading.raw_score is None


class _FakeVlmHandler(BaseHTTPRequestHandler):
    body: dict[str, Any] = {
        "choices": [{"message": {"content": "42"}}],
    }

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        payload = json.dumps(self.body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


@pytest.fixture
def local_vlm_server() -> Any:
    server = HTTPServer(("127.0.0.1", 0), _FakeVlmHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


class _StubClient:
    def complete(self, messages: Any, *, image: Any = None) -> VlmCompletion:
        _ = messages, image
        return VlmCompletion(text="42", raw_score=None)


def test_local_server_reader_reads_via_stub_client() -> None:
    reader = LocalServerDocumentVlmReader(
        device="cpu",
        client=_StubClient(),
        model="fake-ocr",
        spec=ReaderSpec(
            name="doc_vlm",
            family="document_vlm",
            enabled=True,
            min_vram_gb=0,
            min_ram_gb=0,
            device=DeviceKind.CPU,
            capabilities=ReaderCaps(printed=True, layout=True),
            module="torus.readers.document_vlm.local_server",
        ),
    )
    image = Image.new("RGB", (64, 32), (240, 240, 240))
    reading = reader.read(image, _region(), ReadHint(charset=Charset.DIGITS))
    assert reading.error is None
    assert reading.text == "42"
    assert reading.raw_score is None
    assert reading.reader_name == "doc_vlm"


def test_http_client_roundtrip(
    local_vlm_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TORUS_LLM_URL", local_vlm_server)
    client = LocalDocumentVlmClient(
        local_vlm_server,
        model="fake-ocr",
        path="/v1/chat/completions",
        timeout_s=5.0,
    )
    result = client.complete(
        [{"role": "user", "content": "read"}],
        image=Image.new("RGB", (8, 8), (255, 255, 255)),
    )
    assert result.text == "42"
    assert result.raw_score is None


class _MemoryResponse(io.BytesIO):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(body)
        self.status = status


def test_ollama_chat_request_contains_native_image_payload_and_logs_safe_metadata(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, *, timeout: float) -> _MemoryResponse:
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["payload"] = json.loads(request.data)
        return _MemoryResponse(
            200,
            json.dumps(
                {"message": {"role": "assistant", "content": '{"fields": []}'}}
            ).encode(),
        )

    monkeypatch.setattr(
        "torus.readers.document_vlm.local_client.urllib.request.urlopen",
        fake_urlopen,
    )
    caplog.set_level(logging.INFO, logger="torus.readers.document_vlm.local_client")
    client = LocalDocumentVlmClient(
        "http://localhost:11434",
        model="gemma4:26b",
        path="/api/chat",
    )

    result = client.complete(
        [{"role": "user", "content": "Locate fields."}],
        image=Image.new("RGB", (20, 10), "white"),
    )

    payload = seen["payload"]
    encoded_image = payload["messages"][-1]["images"][0]
    decoded_image = Image.open(io.BytesIO(base64.b64decode(encoded_image)))
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["timeout"] == 60.0
    assert payload["model"] == "gemma4:26b"
    assert payload["stream"] is False
    assert decoded_image.size == (20, 10)
    assert result.text == '{"fields": []}'
    assert "api_route='/api/chat'" in caplog.text
    assert "model_id='gemma4:26b'" in caplog.text
    assert "http_status=200" in caplog.text
    assert "image_included=True" in caplog.text
    assert "parse_outcome='success'" in caplog.text


def test_ollama_http_failure_reports_status_without_url_or_response_body(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fake_urlopen(request: Any, *, timeout: float) -> Any:
        _ = timeout
        raise urllib.error.HTTPError(
            request.full_url,
            404,
            "Not Found",
            hdrs=None,
            fp=io.BytesIO(b"sensitive response body"),
        )

    monkeypatch.setattr(
        "torus.readers.document_vlm.local_client.urllib.request.urlopen",
        fake_urlopen,
    )
    caplog.set_level(logging.WARNING, logger="torus.readers.document_vlm.local_client")
    client = LocalDocumentVlmClient(
        "http://localhost:11434",
        model="gemma4:26b",
        path="/api/chat",
    )

    with pytest.raises(ReaderError, match="HTTP 404"):
        client.complete(
            [{"role": "user", "content": "Locate fields."}],
            image=Image.new("RGB", (20, 10), "white"),
        )

    assert "http_status=404" in caplog.text
    assert "exception_category='http_error'" in caplog.text
    assert "sanitized_error='HTTP 404'" in caplog.text
    assert "api_route='/api/chat'" in caplog.text
    assert "image_included=True" in caplog.text
    assert "sensitive response body" not in caplog.text
    assert "http://localhost:11434" not in caplog.text


def test_ollama_structured_request_sends_json_schema_and_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = {
        "type": "object",
        "properties": {"selected_candidate_ids": {"type": "array"}},
        "required": ["selected_candidate_ids"],
        "additionalProperties": False,
    }
    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, *, timeout: float) -> _MemoryResponse:
        seen["timeout"] = timeout
        seen["payload"] = json.loads(request.data)
        return _MemoryResponse(
            200,
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"selected_candidate_ids":[]}',
                    }
                }
            ).encode(),
        )

    monkeypatch.setattr(
        "torus.readers.document_vlm.local_client.urllib.request.urlopen",
        fake_urlopen,
    )
    client = LocalDocumentVlmClient(
        "http://localhost:11434",
        model="gemma4:26b",
        path="/api/chat",
        temperature=0.0,
        num_predict=48,
        num_ctx=16384,
    )

    result = client.complete_structured(
        [{"role": "user", "content": "Select from the candidate IDs."}],
        image=Image.new("RGB", (20, 10), "white"),
        schema=schema,
        timeout_s=12.0,
    )

    payload = seen["payload"]
    assert payload["model"] == "gemma4:26b"
    assert payload["format"] == schema
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["num_predict"] == 48
    assert payload["options"]["num_ctx"] == 16384
    assert seen["timeout"] == 12.0
    assert payload["messages"][-1]["images"]
    assert result.text == '{"selected_candidate_ids":[]}'


def test_ollama_invalid_response_logs_parse_outcome(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fake_urlopen(request: Any, *, timeout: float) -> _MemoryResponse:
        _ = request, timeout
        return _MemoryResponse(200, b'{"unexpected": "shape"}')

    monkeypatch.setattr(
        "torus.readers.document_vlm.local_client.urllib.request.urlopen",
        fake_urlopen,
    )
    caplog.set_level(logging.WARNING, logger="torus.readers.document_vlm.local_client")
    client = LocalDocumentVlmClient(
        "http://localhost:11434",
        model="gemma4:26b",
        path="/api/chat",
    )

    with pytest.raises(ReaderError, match="missing message content"):
        client.complete(
            [{"role": "user", "content": "Locate fields."}],
            image=Image.new("RGB", (20, 10), "white"),
        )

    assert "parse_outcome='missing_message_content'" in caplog.text
    assert "http_status=200" in caplog.text
    assert "image_included=True" in caplog.text


def test_factory_binds_default_model() -> None:
    spec = ReaderSpec(
        name="doc_vlm",
        family="document_vlm",
        enabled=False,
        min_vram_gb=0,
        min_ram_gb=0,
        device=DeviceKind.CPU,
        capabilities=ReaderCaps(printed=True, layout=True),
        module="torus.readers.document_vlm.local_server",
    )
    reader = make_create_reader("some-ocr")(device="cpu", spec=spec)
    assert reader.model_id == "some-ocr"


def test_instantiate_document_vlm_module() -> None:
    modules = ["torus.readers.document_vlm.local_server"]
    for module in modules:
        leaf = module.rsplit(".", 1)[-1]
        spec = ReaderSpec(
            name=leaf,
            family="document_vlm",
            enabled=True,
            min_vram_gb=0,
            min_ram_gb=0,
            device=DeviceKind.CPU,
            capabilities=ReaderCaps(printed=True, layout=True),
            module=module,
        )
        reader = instantiate_reader(spec, device=DeviceKind.CPU)
        assert reader.name == leaf
        assert callable(reader.capabilities)
        assert callable(reader.read)


def test_registry_skips_disabled_document_vlm() -> None:
    from torus.doctor.hardware import HardwareInfo

    cfg = ReadersConfig(
        readers=[
            ReaderSpec(
                name="doc_vlm",
                family="document_vlm",
                enabled=False,
                min_vram_gb=0,
                min_ram_gb=0,
                device=DeviceKind.CPU,
                capabilities=ReaderCaps(printed=True),
                module="torus.readers.document_vlm.local_server",
            )
        ]
    )
    hw = HardwareInfo(
        os_name="Windows",
        os_release="10",
        arch="AMD64",
        python_version="3.12.0",
        cpu_name="Test CPU",
        cpu_count=4,
        ram_gb=32.0,
        gpus=(),
        cuda_available=False,
        notes=(),
    )
    reg = ReaderRegistry(
        cfg,
        hardware=hw,
        extras={"vlm": ExtraStatus("vlm", False, ("torch",))},
    )
    assert reg.skip_reasons().get("doc_vlm") == "disabled"
    assert reg.get("doc_vlm") is None


def test_ollama_stop_reason_and_token_count_are_kept() -> None:
    from torus.readers.document_vlm.local_client import parse_completion

    raw = json.dumps(
        {
            "message": {"content": "{}", "thinking": "abc"},
            "done_reason": "length",
            "eval_count": 4096,
        }
    )
    completion = parse_completion(raw, openai_style=False)
    assert completion.done_reason == "length"
    assert completion.output_tokens == 4096
    assert completion.thinking_chars == 3
