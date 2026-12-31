"""Optional remote OpenAI-compatible model server (stdlib only).

Unset by default: Torus then talks to loopback servers only. Filling in the
``TORUS_REMOTE_LLM_*`` values (environment or the git-ignored ``.env`` file) is
the explicit opt-in that sends document content to that one URL. Every other
non-loopback host is still refused. Never logs prompts, replies or credentials.

``python -m torus.core.remote_llm`` checks the connection with synthetic input.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from torus.core.errors import ConfigError
from torus.logging import get_logger

ENV_FILE_ENV = "TORUS_ENV_FILE"
URL_ENV = "TORUS_REMOTE_LLM_URL"
API_KEY_ENV = "TORUS_REMOTE_LLM_API_KEY"
HEADER_ID_ENV = "TORUS_REMOTE_LLM_ID"
MODEL_ENV = "TORUS_REMOTE_LLM_MODEL"
CHAT_PATH = "/chat/completions"
MAX_ATTEMPTS = 3
RETRY_DELAY_S = 5.0
# Any fixed number: it only makes a server repeat its random choices, if it has any.
SEED = 42
# A served model answers in seconds to minutes; hours only make sense for a model
# running on this computer's processor.
TIMEOUT_ENV = "TORUS_REMOTE_LLM_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 900.0
log = get_logger(__name__)
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RemoteLlm:
    """Where to send requests, and the credentials to send with them."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    header_id: str = field(default="", repr=False)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would forward the API key to a host nobody configured."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def load_remote_llm() -> RemoteLlm | None:
    """Return the configured remote server, or ``None`` when no URL is set."""
    file_values = _read_env_file(_env_file())

    def value(name: str) -> str:
        return (os.environ.get(name) or file_values.get(name, "")).strip()

    url = value(URL_ENV).rstrip("/").removesuffix(CHAT_PATH)
    if not url:
        return None
    missing = [name for name in (API_KEY_ENV, MODEL_ENV) if not value(name)]
    if missing:
        raise ConfigError(f"{URL_ENV} is set but missing: {', '.join(missing)}")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ConfigError(f"{URL_ENV} must be a full http(s) URL")
    return RemoteLlm(
        base_url=url,
        model=value(MODEL_ENV),
        api_key=value(API_KEY_ENV),
        header_id=value(HEADER_ID_ENV),
    )


def remote_for(base_url: str) -> RemoteLlm | None:
    """Return the remote settings only when ``base_url`` is exactly that server."""
    remote = load_remote_llm()
    if remote is not None and base_url.rstrip("/") == remote.base_url:
        return remote
    return None


# Set once when the server refuses to return token scores.
_no_token_scores: list[bool] = []
_REFUSED_STATUS = frozenset({400, 422})


def post_chat(
    remote: RemoteLlm, payload: Mapping[str, object], *, timeout_s: float
) -> tuple[int, str]:
    """POST a streamed chat completion; return status and one plain JSON reply.

    Retries refused/dropped connections, rate limits and 5xx, and a timeout once.
    The time limit covers the whole reply, not only each wait for more data.
    """
    timeout_s = min(timeout_s, _timeout_limit())
    timeouts = 0
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {remote.api_key}",
        "User-Agent": "python-client",
    }
    if remote.header_id:
        headers["id"] = remote.header_id
    if _no_token_scores:
        payload = {k: v for k, v in payload.items() if k != "logprobs"}
    body = json.dumps({"seed": SEED, **payload, "stream": True}).encode("utf-8")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(
            remote.base_url + CHAT_PATH, data=body, headers=headers, method="POST"
        )
        log.info(
            f"Gemma request sent ({len(body) / 1024:.0f} KB, "
            f"attempt {attempt}/{MAX_ATTEMPTS}); waiting for reply"
        )
        started = time.perf_counter()
        try:
            with _opener.open(request, timeout=timeout_s) as response:
                raw = _read_all(response, started + timeout_s).decode("utf-8")
                status = int(response.status)
            reply = merge_stream(raw)
            log.info(
                f"Gemma replied: HTTP {status} in {time.perf_counter() - started:.1f}s"
                + _tokens_used(reply)
            )
            return status, reply
        except (urllib.error.URLError, ConnectionError, http.client.HTTPException) as e:
            if (
                isinstance(e, urllib.error.HTTPError)
                and e.code in _REFUSED_STATUS
                and "logprobs" in payload
            ):
                # Scores are optional: a server without them must still be usable.
                _no_token_scores.append(True)
                log.warning("Gemma server gives no confidence scores; going on without")
                return post_chat(remote, payload, timeout_s=timeout_s)
            retry = attempt < MAX_ATTEMPTS and _retryable(e)
            reason = (
                f"HTTP {e.code}"
                if isinstance(e, urllib.error.HTTPError)
                else type(e).__name__
            )
            log.warning(
                f"Gemma request FAILED: {reason} after "
                f"{time.perf_counter() - started:.1f}s; "
                + (f"retrying in {RETRY_DELAY_S:.0f}s" if retry else "giving up")
            )
            if not retry:
                raise
        except TimeoutError:
            timeouts += 1
            again = timeouts < 2 and attempt < MAX_ATTEMPTS
            log.warning(
                f"Gemma request FAILED: no full reply within {timeout_s:.0f}s; "
                + ("trying once more" if again else "giving up")
            )
            if not again:
                raise
        time.sleep(RETRY_DELAY_S)
    raise AssertionError("unreachable")


def _tokens_used(reply: str) -> str:
    """The end of the log line, which ``RunLog`` adds up; empty if not reported."""
    try:
        usage = json.loads(reply)["usage"]
        read, written = usage["prompt_tokens"], usage["completion_tokens"]
        return f", {read:d} tokens in, {written:d} out"
    except (ValueError, LookupError, TypeError):
        return ""


def _read_all(response: Any, deadline: float) -> bytes:
    """The whole reply; a server that keeps trickling data cannot hold a run."""
    parts: list[bytes] = []
    while part := response.read1(65536):
        parts.append(part)
        if time.perf_counter() > deadline:
            raise TimeoutError("the reply was still arriving at the time limit")
    return b"".join(parts)


def _timeout_limit() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    try:
        limit = float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        limit = 0.0
    if not 0 < limit < float("inf"):
        raise ConfigError(f"{TIMEOUT_ENV} must be a positive number of seconds")
    return limit


def merge_stream(raw: str) -> str:
    """Join server-sent chunks into one chat reply; pass plain JSON through."""
    events = [line[5:].strip() for line in raw.split("\n") if line.startswith("data:")]
    if not events:
        return raw
    text: list[str] = []
    finish_reason: str | None = None
    usage: object = None
    scores: list[object] = []
    for event in events:
        if event == "[DONE]":
            finish_reason = finish_reason or "stop"
            break
        try:
            chunk = json.loads(event)
        except json.JSONDecodeError:
            return ""  # callers report an unreadable reply, never a partial one
        if not isinstance(chunk, dict) or chunk.get("error"):
            return ""
        usage = chunk.get("usage") or usage
        for choice in (chunk.get("choices") or [])[:1]:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str):
                text.append(content)
            finish_reason = choice.get("finish_reason") or finish_reason
            logprobs = choice.get("logprobs")
            if isinstance(logprobs, dict):
                scores.extend(logprobs.get("content") or [])
    if finish_reason is None:
        return ""  # the stream was cut before the model finished
    return json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "".join(text)},
                    "finish_reason": finish_reason,
                    **({"logprobs": {"content": scores}} if scores else {}),
                }
            ],
            "usage": usage,
        }
    )


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRY_STATUS
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, TimeoutError)
    return True


def _env_file() -> Path:
    override = os.environ.get(ENV_FILE_ENV, "").strip()
    # src/torus/core/remote_llm.py -> parents[3] == repo root
    return Path(override) if override else Path(__file__).resolve().parents[3] / ".env"


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    # utf-8-sig: Windows editors may add a byte-order mark.
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("\"'")
    return values


def _check() -> int:
    """Probe the three abilities Torus needs, using synthetic input only."""
    from PIL import Image

    remote = load_remote_llm()
    if remote is None:
        print(f"Remote model is not configured: {URL_ENV} is empty.")
        return 2
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    question = "What is 2+2?"
    probes: list[tuple[str, object, dict[str, object]]] = [
        ("text", question, {}),
        (
            "image",
            [
                {"type": "text", "text": "What colour is this image? One word."},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
            {},
        ),
        (
            "json schema",
            question,
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "check", "strict": True, "schema": schema},
                }
            },
        ),
    ]
    failed = False
    for name, content, extra in probes:
        payload = {
            "model": remote.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 64,
            "temperature": 0.0,
            **extra,
        }
        try:
            _, raw = post_chat(remote, payload, timeout_s=60.0)
            answer = str(json.loads(raw)["choices"][0]["message"]["content"])
            if name == "json schema":
                ok = json.loads(answer) == {"answer": 4}
            else:
                ok = ("4" if name == "text" else "red") in answer.lower()
            outcome = "OK" if ok else "FAILED (unexpected answer)"
        except urllib.error.HTTPError as exc:
            ok, outcome = False, f"FAILED (HTTP {exc.code})"
        except (OSError, http.client.HTTPException, ValueError, LookupError) as exc:
            ok, outcome = False, f"FAILED ({type(exc).__name__})"
        failed = failed or not ok
        print(f"{name}: {outcome}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_check())
