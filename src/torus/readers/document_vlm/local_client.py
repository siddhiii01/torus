"""Local/internal HTTP client for document VLMs (stdlib only).

Mirrors the classify VLM client contract but lives under ``readers/`` so stages
do not import each other. Refuses non-local hosts, except the one remote server
configured in ``torus.core.remote_llm``. Never logs response text.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import math
import os
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse, urlsplit

from PIL import Image

from torus.core.errors import ReaderError
from torus.core.remote_llm import CHAT_PATH, post_chat, remote_for
from torus.logging import get_logger

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_ENDPOINT_ENV = "TORUS_LLM_URL"
_DEFAULT_OPENAI_PATH = "/v1/chat/completions"
_DEFAULT_OLLAMA_PATH = "/api/chat"
_PATH_ENV = "TORUS_DOC_VLM_PATH"
_CLIENT_VERSION = "1"
log = get_logger(__name__)


@dataclass(frozen=True)
class VlmCompletion:
    """Parsed model reply. ``raw_score`` is only set from real log-probs."""

    text: str
    raw_score: float | None = None
    duration_ms: float | None = None
    configured_timeout_s: float | None = None
    status_code: int | None = None
    model_id: str | None = None
    image_included: bool | None = None
    # Why generation stopped ("stop" = finished, "length" = cut at the token
    # limit) and how many tokens were written; both are metadata, not content.
    done_reason: str | None = None
    output_tokens: int | None = None
    thinking_chars: int = 0
    # Each written token with its probability, when asked for and given. Content:
    # never log it.
    tokens: tuple[tuple[str, float], ...] = ()


@runtime_checkable
class DocumentVlmClient(Protocol):
    """Minimal chat+image contract for document-VLM readers."""

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        image: Image.Image | None = None,
    ) -> VlmCompletion: ...


def resolve_endpoint_url(*, endpoint_env: str = _DEFAULT_ENDPOINT_ENV) -> str | None:
    """Return the configured local base URL, or ``None`` when unset."""
    value = os.environ.get(endpoint_env, "").strip()
    return value or None


def resolve_api_path() -> str:
    """Path under the base URL; OpenAI-compatible by default (vLLM)."""
    override = os.environ.get(_PATH_ENV, "").strip()
    if override:
        return override if override.startswith("/") else f"/{override}"
    return _DEFAULT_OPENAI_PATH


def assert_local_url(base_url: str) -> None:
    """Raise ``ReaderError`` unless the endpoint host is loopback."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return
    raise ReaderError(f"document VLM endpoint host {host!r} is not loopback")


class LocalVlmRequestError(ReaderError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None,
        exception_category: str,
        parse_outcome: str,
        duration_ms: float,
        configured_timeout_s: float,
        model_id: str,
        image_included: bool,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.exception_category = exception_category
        self.parse_outcome = parse_outcome
        self.duration_ms = duration_ms
        self.configured_timeout_s = configured_timeout_s
        self.model_id = model_id
        self.image_included = image_included


class LocalDocumentVlmClient:
    """POST chat+image to a local Ollama or OpenAI-compatible server."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        path: str | None = None,
        timeout_s: float = 60.0,
        temperature: float = 0.0,
        keep_alive: str | int = "5m",
        num_predict: int | None = None,
        num_ctx: int | None = None,
        think: bool | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._path = path if path is not None else resolve_api_path()
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._keep_alive = keep_alive
        if num_predict is not None and num_predict <= 0:
            raise ValueError("num_predict must be positive")
        self._num_predict = num_predict
        # Ollama's default context window is a few thousand tokens. A page image
        # plus a long field list plus a JSON answer overflows it, and Ollama
        # then silently drops the start of the prompt.
        if num_ctx is not None and num_ctx <= 0:
            raise ValueError("num_ctx must be positive")
        self._num_ctx = num_ctx
        # None leaves the server default. False stops a reasoning model from
        # writing hidden "thinking" tokens before the answer, which costs time.
        self._think = think
        self._remote = remote_for(self._base_url)
        if self._remote is None:
            assert_local_url(self._base_url)
        else:
            self._path = CHAT_PATH
        self._scope = "loopback" if self._remote is None else "remote"

    @property
    def model(self) -> str:
        return self._model

    @property
    def path(self) -> str:
        return self._path

    def complete_structured(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        image: Image.Image | None,
        schema: dict[str, Any],
        timeout_s: float | None = None,
        more_images: Sequence[Image.Image] = (),
        token_scores: bool = False,
    ) -> VlmCompletion:
        """Request a JSON-schema-constrained reply from a local chat endpoint."""
        return self.complete(
            messages,
            image=image,
            format_schema=schema,
            timeout_s=timeout_s,
            more_images=more_images,
            token_scores=token_scores,
        )

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        image: Image.Image | None = None,
        format_schema: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        more_images: Sequence[Image.Image] = (),
        token_scores: bool = False,
    ) -> VlmCompletion:
        """One chat reply; ``more_images`` follow ``image`` in the same request."""
        if not self._model:
            raise ReaderError("document VLM model id is unset")
        request_timeout_s = self._timeout_s if timeout_s is None else timeout_s
        if not math.isfinite(request_timeout_s) or request_timeout_s <= 0:
            raise ValueError("request timeout must be a positive finite number")
        images = [] if image is None else [image, *more_images]
        if self._is_ollama_path():
            payload = self._ollama_payload(
                messages,
                images=images,
                format_schema=format_schema,
            )
        else:
            payload = self._openai_payload(
                messages,
                images=images,
                format_schema=format_schema,
            )
            if token_scores and self._remote is not None:
                payload["logprobs"] = True

        url = f"{self._base_url}{self._path}"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        api_route = _safe_api_route(self._path)
        image_included = _payload_includes_image(payload)
        request_meta = {
            "model_id": self._model,
            "image_included": image_included,
            "crop_count": 1 if image_included else 0,
            "payload_bytes": len(body),
            "configured_timeout_s": request_timeout_s,
            "module_path": __name__,
            "module_version": _CLIENT_VERSION,
        }
        started = time.perf_counter()
        http_status: int | None = None
        try:
            if self._remote is not None:
                http_status, raw = post_chat(
                    self._remote, payload, timeout_s=request_timeout_s
                )
            else:
                with urllib.request.urlopen(
                    request, timeout=request_timeout_s
                ) as response:
                    http_status = int(response.status)
                    raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            log.warning(
                "local_vlm_request_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=exc.code,
                status_code=exc.code,
                exception_category="http_error",
                parse_outcome="request_error",
                sanitized_error=f"HTTP {exc.code}",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                f"local document VLM request failed: HTTP {exc.code}",
                status_code=exc.code,
                exception_category="http_error",
                parse_outcome="request_error",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc
        except urllib.error.URLError as exc:
            category, safe_message = _safe_url_error(exc)
            log.warning(
                "local_vlm_request_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=http_status,
                status_code=http_status,
                exception_category=category,
                parse_outcome="request_error",
                sanitized_error=safe_message,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                f"local document VLM request failed: {safe_message}",
                status_code=http_status,
                exception_category=category,
                parse_outcome="request_error",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc
        except http.client.HTTPException as exc:
            log.warning(
                "local_vlm_request_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=None,
                status_code=None,
                exception_category=type(exc).__name__,
                parse_outcome="request_error",
                sanitized_error="local endpoint returned an invalid HTTP response",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                "local document VLM request failed: invalid HTTP response",
                status_code=None,
                exception_category=type(exc).__name__,
                parse_outcome="request_error",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc
        except (TimeoutError, OSError) as exc:
            category, safe_message = _safe_os_error(exc)
            log.warning(
                "local_vlm_request_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=None,
                status_code=None,
                exception_category=category,
                parse_outcome="request_error",
                sanitized_error=safe_message,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                f"local document VLM request failed: {safe_message}",
                status_code=None,
                exception_category=category,
                parse_outcome="request_error",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc
        except UnicodeDecodeError as exc:
            log.warning(
                "local_vlm_response_parse_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=None,
                status_code=None,
                exception_category=type(exc).__name__,
                parse_outcome="invalid_utf8",
                sanitized_error="response was not valid UTF-8",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                "document VLM response was not valid UTF-8",
                status_code=None,
                exception_category=type(exc).__name__,
                parse_outcome="invalid_utf8",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc

        try:
            completion = parse_completion(raw, openai_style=not self._is_ollama_path())
        except ReaderError as exc:
            log.warning(
                "local_vlm_response_parse_failed",
                endpoint_scope=self._scope,
                api_route=api_route,
                **request_meta,
                http_status=http_status,
                status_code=http_status,
                exception_category=type(exc).__name__,
                parse_outcome=_parse_failure_outcome(exc),
                sanitized_error="response parsing failed",
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise LocalVlmRequestError(
                str(exc),
                status_code=http_status,
                exception_category=type(exc).__name__,
                parse_outcome=_parse_failure_outcome(exc),
                duration_ms=(time.perf_counter() - started) * 1000.0,
                configured_timeout_s=request_timeout_s,
                model_id=self._model,
                image_included=image_included,
            ) from exc

        duration_ms = (time.perf_counter() - started) * 1000.0
        log.info(
            "local_vlm_response_parsed",
            endpoint_scope=self._scope,
            api_route=api_route,
            **request_meta,
            http_status=http_status,
            status_code=http_status,
            parse_outcome="success",
            duration_ms=duration_ms,
            done_reason=completion.done_reason,
            output_tokens=completion.output_tokens,
            thinking_chars=completion.thinking_chars,
        )
        return VlmCompletion(
            text=completion.text,
            raw_score=completion.raw_score,
            duration_ms=duration_ms,
            configured_timeout_s=request_timeout_s,
            status_code=http_status,
            model_id=self._model,
            image_included=image_included,
            done_reason=completion.done_reason,
            output_tokens=completion.output_tokens,
            thinking_chars=completion.thinking_chars,
            tokens=completion.tokens,
        )

    def _is_ollama_path(self) -> bool:
        return self._path.rstrip("/").endswith("/api/chat") or self._path in {
            _DEFAULT_OLLAMA_PATH,
            "/api/generate",
        }

    def _ollama_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[Image.Image],
        format_schema: dict[str, Any] | None,
    ) -> dict[str, object]:
        msgs: list[dict[str, object]] = [dict(m) for m in messages]
        if images:
            for msg in reversed(msgs):
                if msg.get("role") == "user":
                    msg["images"] = [image_to_jpeg_b64(image) for image in images]
                    break
        payload: dict[str, object] = {
            "model": self._model,
            "messages": msgs,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"temperature": self._temperature},
        }
        options = payload["options"]
        if self._num_predict is not None and isinstance(options, dict):
            options["num_predict"] = self._num_predict
        if self._num_ctx is not None and isinstance(options, dict):
            options["num_ctx"] = self._num_ctx
        if self._think is not None:
            payload["think"] = self._think
        if format_schema is not None:
            payload["format"] = format_schema
        return payload

    def _openai_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[Image.Image],
        format_schema: dict[str, Any] | None,
    ) -> dict[str, object]:
        openai_msgs: list[dict[str, object]] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if images and role == "user" and msg is messages[-1]:
                openai_msgs.append(
                    {
                        "role": role,
                        "content": [
                            {"type": "text", "text": str(content)},
                            *(
                                {"type": "image_url", "image_url": {"url": url}}
                                for url in map(_data_url, images)
                            ),
                        ],
                    }
                )
            else:
                openai_msgs.append({"role": role, "content": str(content)})
        # Log-probs are asked for only by ``complete(token_scores=True)`` and only
        # from the remote server, which is retried without them if it refuses.
        payload: dict[str, object] = {
            "model": self._model,
            "messages": openai_msgs,
            "temperature": self._temperature,
            "stream": False,
        }
        if self._num_predict is not None:
            payload["max_tokens"] = self._num_predict
        if format_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "torus_response",
                    "strict": True,
                    "schema": format_schema,
                },
            }
        return payload


def _data_url(image: Image.Image) -> str:
    return f"data:image/jpeg;base64,{image_to_jpeg_b64(image)}"


def image_to_jpeg_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _safe_api_route(path: str) -> str:
    """Keep only the route path; never expose query parameters or fragments."""
    route = urlsplit(path).path
    return route if route.startswith("/") else "/"


def _payload_includes_image(payload: dict[str, object]) -> bool:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        if isinstance(message.get("images"), list) and message["images"]:
            return True
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for part in content
        ):
            return True
    return False


def _safe_url_error(exc: urllib.error.URLError) -> tuple[str, str]:
    reason = exc.reason
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout", "request timed out"
    if isinstance(reason, ConnectionRefusedError):
        return "connection_refused", "local endpoint refused the connection"
    if isinstance(reason, OSError):
        category, message = _safe_os_error(reason)
        return category, message
    return "url_error", "local endpoint connection failed"


def _safe_os_error(exc: OSError) -> tuple[str, str]:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout", "request timed out"
    if isinstance(exc, ConnectionRefusedError):
        return "connection_refused", "local endpoint refused the connection"
    return "os_error", "local endpoint request failed"


def _parse_failure_outcome(exc: ReaderError) -> str:
    message = str(exc)
    if "was not JSON" in message:
        return "invalid_json"
    if "missing message content" in message:
        return "missing_message_content"
    return "invalid_response"


def parse_completion(raw: str, *, openai_style: bool = True) -> VlmCompletion:
    """Extract assistant text and optional log-prob score. No invented scores."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReaderError("document VLM response was not JSON") from exc

    if not isinstance(data, dict):
        raise ReaderError("document VLM response was not an object")
    text = _extract_text(data)
    if text is None:
        raise ReaderError("document VLM response missing message content")

    score: float | None = None
    if openai_style:
        score = _score_from_openai_logprobs(data)
    done_reason, output_tokens = _stop_metadata(data)
    message = data.get("message")
    thinking = message.get("thinking") if isinstance(message, dict) else None
    return VlmCompletion(
        text=text,
        raw_score=score,
        done_reason=done_reason,
        output_tokens=output_tokens,
        thinking_chars=len(thinking) if isinstance(thinking, str) else 0,
        tokens=_token_scores(data) if openai_style else (),
    )


def _stop_metadata(data: dict[str, Any]) -> tuple[str | None, int | None]:
    """Read the stop reason and output token count (Ollama or OpenAI shape)."""
    reason = data.get("done_reason")
    tokens = data.get("eval_count")
    choices = data.get("choices")
    if reason is None and isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            reason = first.get("finish_reason")
    usage = data.get("usage")
    if tokens is None and isinstance(usage, dict):
        tokens = usage.get("completion_tokens")
    return (
        reason if isinstance(reason, str) else None,
        tokens if isinstance(tokens, int) and not isinstance(tokens, bool) else None,
    )


def _extract_text(data: dict[str, Any]) -> str | None:
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return str(message["content"])

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return str(msg["content"])
            if isinstance(first.get("text"), str):
                return str(first["text"])

    if isinstance(data.get("response"), str):
        return str(data["response"])
    return None


def _token_scores(data: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    try:
        content = data["choices"][0]["logprobs"]["content"]
        return tuple(
            (str(t["token"]), min(1.0, math.exp(float(t["logprob"])))) for t in content
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return ()


def _score_from_openai_logprobs(data: dict[str, Any]) -> float | None:
    """Mean token probability from chat ``logprobs`` when the server provides it."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    logprobs = first.get("logprobs")
    if not isinstance(logprobs, dict):
        return None
    content = logprobs.get("content")
    if not isinstance(content, list) or not content:
        return None

    probs: list[float] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        lp = item.get("logprob")
        if isinstance(lp, (int, float)):
            probs.append(math.exp(float(lp)))
    if not probs:
        return None
    mean = sum(probs) / len(probs)
    if mean != mean or not 0.0 <= mean <= 1.0:
        return None
    return mean
