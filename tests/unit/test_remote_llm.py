"""Remote OpenAI-compatible model: opt-in, credentials, streaming, wiring."""

from __future__ import annotations

import csv
import json
import threading
import urllib.error
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from torus.classify.vlm_client import build_default_vlm_client
from torus.config import load_config
from torus.config.schemas import MappingConfig
from torus.core import remote_llm
from torus.core.errors import ConfigError, ReaderError
from torus.mapping.llm_client import build_default_llm_client
from torus.readers.document_vlm.local_client import LocalDocumentVlmClient
from torus.readers.general_vlm.local_vlm import LocalVlmReader
from torus.run_log import RunLog

KEY = "test-key"


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.statuses: list[int] = []
        self.location: str | None = None
        self.reply = '{"text": "ok"}'
        self.usage: dict[str, int] | None = None
        self.url = ""


@pytest.fixture()
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeServer]:
    state = FakeServer()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            headers = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append((self.path, headers, body))
            status = state.statuses.pop(0) if state.statuses else 200
            half = len(state.reply) // 2
            chunks: list[dict[str, Any]] = [
                {"choices": [{"delta": {"content": part}}]}
                for part in (state.reply[:half], state.reply[half:])
            ]
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            if state.usage is not None:
                chunks.append({"choices": [], "usage": state.usage})
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            raw = (data + "data: [DONE]\n\n").encode()
            self.send_response(status)
            if state.location is not None:
                self.send_header("Location", state.location)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{httpd.server_port}/v1"
    env = tmp_path / "remote.env"
    env.write_text(
        f"# comment\nTORUS_REMOTE_LLM_URL={state.url}/\n"
        f'TORUS_REMOTE_LLM_API_KEY="{KEY}"\n'
        "TORUS_REMOTE_LLM_ID=user-1\nTORUS_REMOTE_LLM_MODEL=gemma-it\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setenv(remote_llm.ENV_FILE_ENV, str(env))
    monkeypatch.setattr(remote_llm, "RETRY_DELAY_S", 0.0)
    yield state
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _remote() -> remote_llm.RemoteLlm:
    remote = remote_llm.load_remote_llm()
    assert remote is not None
    return remote


def test_unset_means_local_only() -> None:
    assert remote_llm.load_remote_llm() is None


def test_partial_settings_fail_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(remote_llm.URL_ENV, "https://models.example/v1")
    with pytest.raises(ConfigError, match="API_KEY"):
        remote_llm.load_remote_llm()


def test_only_the_configured_url_is_allowed(server: FakeServer) -> None:
    assert remote_llm.remote_for(server.url) == _remote()
    assert KEY not in repr(_remote())
    with pytest.raises(ReaderError, match="not loopback"):
        LocalDocumentVlmClient("https://example.com/v1", model="m")


def test_reader_uses_remote_with_credentials_and_image(server: FakeServer) -> None:
    client = LocalVlmReader(model="gemma-it")._build_client(77)
    result = client.complete_structured(
        [{"role": "user", "content": "read"}],
        image=Image.new("RGB", (8, 8)),
        schema={"type": "object"},
    )
    assert result.text == server.reply
    assert result.done_reason == "stop"
    path, headers, body = server.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["authorization"] == f"Bearer {KEY}"
    assert headers["id"] == "user-1"
    assert (body["model"], body["max_tokens"]) == ("gemma-it", 77)
    assert body["stream"] is True
    assert body["seed"] == remote_llm.SEED
    assert body["messages"][0]["content"][1]["type"] == "image_url"
    assert body["response_format"]["type"] == "json_schema"


def test_classifier_and_mapper_use_remote(server: FakeServer) -> None:
    config = load_config()
    vlm = build_default_vlm_client(config.pipeline.classify.vlm)
    assert vlm is not None
    image = Image.new("RGB", (8, 8))
    messages = [{"role": "user", "content": "x"}]
    assert vlm.complete(messages, image=image) == server.reply
    llm = build_default_llm_client(MappingConfig(enabled=True, model="gemma-it"))
    assert llm is not None
    assert llm.complete_json(messages, {"type": "object"}) == server.reply
    classify_body, map_body = (request[2] for request in server.requests)
    assert classify_body["messages"][0]["content"][1]["type"] == "image_url"
    assert "options" not in classify_body and "options" not in map_body
    assert map_body["response_format"]["type"] == "json_schema"


def test_config_records_remote_model_and_drops_hardware_needs(
    server: FakeServer,
) -> None:
    config = load_config()
    reader = next(r for r in config.readers.readers if r.family == "general_vlm")
    assert (reader.model, reader.min_ram_gb) == ("gemma-it", 0.0)
    assert reader.version is not None and reader.version.endswith("+gemma-it")
    assert config.pipeline.classify.vlm.model == "gemma-it"
    assert config.pipeline.mapping.model == "gemma-it"


def test_server_errors_are_retried_but_bad_requests_are_not(
    server: FakeServer,
) -> None:
    server.statuses = [503, 429]
    assert remote_llm.post_chat(_remote(), {}, timeout_s=5)[0] == 200
    assert len(server.requests) == 3
    server.statuses = [401]
    with pytest.raises(urllib.error.HTTPError) as caught:
        remote_llm.post_chat(_remote(), {}, timeout_s=5)
    caught.value.close()
    assert len(server.requests) == 4


def test_redirects_are_not_followed(server: FakeServer) -> None:
    server.statuses = [302]
    server.location = f"{server.url}/elsewhere"
    with pytest.raises(urllib.error.HTTPError) as caught:
        remote_llm.post_chat(_remote(), {}, timeout_s=5)
    caught.value.close()
    assert len(server.requests) == 1


def test_stream_cut_midway_is_not_returned_as_an_answer() -> None:
    chunk = json.dumps({"choices": [{"delta": {"content": "part"}}]})
    assert remote_llm.merge_stream(f"data: {chunk}\n\n") == ""
    assert remote_llm.merge_stream('{"choices": []}') == '{"choices": []}'


def test_requests_are_logged_without_content_or_credentials(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    server.statuses = [503]
    with caplog.at_level("INFO", logger="torus.core.remote_llm"):
        remote_llm.post_chat(
            _remote(), {"messages": [{"content": "private words"}]}, timeout_s=5
        )
    assert "FAILED: HTTP 503" in caplog.text
    assert "attempt 2/3" in caplog.text and "replied: HTTP 200" in caplog.text
    for secret in ("private words", KEY, "user-1", server.reply):
        assert secret not in caplog.text


def test_every_step_gets_the_tokens_of_its_own_requests(
    server: FakeServer, tmp_path: Path
) -> None:
    times, saved = tmp_path / "a_times.csv", tmp_path / "a_logs.txt"

    def ask() -> None:
        remote_llm.post_chat(_remote(), {}, timeout_s=5)

    with RunLog(saved, [], times) as log:
        log("STEP 1/7 LOAD: reading the file")
        for page in (1, 2):
            log(f"STEP 4/7 FIND FIELDS: page {page}, looking for 3 field(s)")
            server.usage = {"prompt_tokens": 1000 * page, "completion_tokens": 30}
            server.statuses = [503]  # a refused try used no tokens
            ask()
            ask()
        log("STEP 6/7 MAP: placing values into Excel columns")
        server.usage = None  # this server does not say: blank, never a made-up 0
        ask()
        log.finish()

    with times.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["Step"], r["Input tokens"], r["Output tokens"]) for r in rows] == [
        ("1", "", ""),
        ("4", "2000", "60"),
        ("4", "4000", "60"),
        ("6", "", ""),
    ]
    totals = {
        line.split(": ")[0].split(" ", 1)[1]: line
        for line in saved.read_text(encoding="utf-8").splitlines()
        if " time of " in line
    }
    assert "tokens" not in totals["time of step 1 LOAD"]
    for name in ("time of step 4 FIND FIELDS", "time of all steps"):
        assert totals[name].endswith(", 6000 tokens in, 120 out")
