"""The model's own confidence: where it comes from and how it picks a spelling."""

from __future__ import annotations

import json
import math
import urllib.error
from typing import Any

import pytest

from torus.config import load_config
from torus.core import remote_llm
from torus.core.models import BBox, FieldValue, TranscribedText
from torus.core.remote_llm import RemoteLlm, merge_stream, post_chat
from torus.core.types import FieldStatus
from torus.mapping.rows import PageOwner
from torus.readers.document_vlm import local_client
from torus.readers.document_vlm.local_client import parse_completion
from torus.readers.general_vlm.transcription import (
    fields_for_item,
    parse_answers,
    value_confidences,
)
from torus.service.readings import SavedPage, SavedReadings, rebuild

TEMPLATE = load_config().template("deb_v1").model_copy(update={"leave_empty": []})
PIECE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
REPLY = (
    '{"items": [{"label": "PIN", "value": "400 001"}, {"label": "X", "value": null}]}'
)


def _tokens(**weak: float) -> list[tuple[str, float]]:
    """The reply cut into small tokens; named pieces get a low probability."""
    pieces = [REPLY[i : i + 3] for i in range(0, len(REPLY), 3)]
    return [(p, next((w for t, w in weak.items() if t in p), 1.0)) for p in pieces]


def test_the_weakest_part_of_the_value_counts() -> None:
    assert value_confidences(REPLY, _tokens()) == [1.0, None]
    position = REPLY.index("001")
    tokens = [(ch, 0.4 if i == position else 1.0) for i, ch in enumerate(REPLY)]
    assert value_confidences(REPLY, tokens) == [0.4, None]
    # An unsure label or bracket says nothing about the value.
    tokens = [(ch, 0.1 if ch in '{}[]":PIN' else 0.9) for ch in REPLY]
    assert value_confidences(REPLY, tokens) == [0.9, None]


def test_no_score_is_made_up() -> None:
    assert value_confidences(REPLY, []) == []
    assert value_confidences(REPLY, [("something else", 1.0)]) == []
    assert parse_answers(REPLY)[0][0].confidence is None
    tricky = json.dumps({"items": [{"label": "a", "value": 'x "value": "9"'}]})
    assert len(value_confidences(tricky, [(tricky, 0.5)])) == 1


def test_scores_survive_the_stream() -> None:
    parts = [REPLY[i : i + 5] for i in range(0, len(REPLY), 5)]
    chunks: list[dict[str, Any]] = [
        {
            "choices": [
                {
                    "delta": {"content": part},
                    "logprobs": {"content": [{"token": part, "logprob": -0.1}]},
                }
            ]
        }
        for part in parts
    ]
    chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    raw = merge_stream("\n".join(f"data: {json.dumps(c)}" for c in chunks))
    completion = parse_completion(raw)
    item = parse_answers(completion.text, completion.tokens)[0][0]
    assert item.confidence == pytest.approx(math.exp(-0.1))


def test_a_server_without_scores_is_still_used(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    class Reply:
        status = 200
        _left = [b'{"choices": []}']

        def read1(self, _n: int) -> bytes:
            return self._left.pop() if self._left else b""

        def __enter__(self) -> Reply:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    class Opener:
        def open(self, request: Any, timeout: float) -> Reply:
            sent.append(json.loads(request.data))
            if "logprobs" in sent[-1]:
                raise urllib.error.HTTPError(request.full_url, 400, "no", None, None)  # type: ignore[arg-type]
            return Reply()

    monkeypatch.setattr(remote_llm, "_opener", Opener())
    monkeypatch.setattr(remote_llm, "_no_token_scores", [])
    remote = RemoteLlm(base_url="http://127.0.0.1:1/v1", api_key="k", model="m")
    for _ in range(2):
        assert (
            post_chat(remote, {"model": "m", "logprobs": True}, timeout_s=5)[0] == 200
        )
    assert ["logprobs" in body for body in sent] == [True, False, False]


Reads = list[tuple[str, str, float | None, bool | None]]


def _name(reads: Reads) -> tuple[object, str]:
    saved = SavedReadings(
        file_stem="scan",
        document_id="d",
        template_id="deb_v1",
        page_count=len(reads),
        owners=[PageOwner(page_index=i, person_index=0) for i in range(len(reads))],
        pages=[
            SavedPage(
                index=i,
                page_type=page_type,
                texts=[
                    TranscribedText(
                        label="Applicant Name",
                        value=value,
                        piece=PIECE,
                        model_confidence=confidence,
                        second_reader_agrees=agrees,
                    )
                ],
            )
            for i, (page_type, value, confidence, agrees) in enumerate(reads)
        ],
    )
    cell = rebuild(saved, TEMPLATE, config_hash="c").rows[0]["customer_name"]
    return cell.value, cell.reason or ""


FORM, REPORT, MEMO = "application_form", "verification_report", "approval_memo"


def test_the_surest_spelling_wins_over_the_most_frequent() -> None:
    value, reason = _name(
        [
            (REPORT, "TESTY SAMPLEMEN", 0.55, None),
            (FORM, "TESTY SAMPLEMEN", 0.60, None),
            (MEMO, "TESTY SAMPLEMAN", 0.99, None),
        ]
    )
    assert value == "TESTY SAMPLEMAN"
    assert "SUREST" in reason and "TESTY SAMPLEMEN" in reason  # the other is listed


@pytest.mark.parametrize("confidence", [None, 0.98])
def test_the_second_reader_decides_when_confidence_does_not(
    confidence: float | None,
) -> None:
    value, _ = _name(
        [
            (REPORT, "TESTY SAMPLEMEN", confidence, None),
            (FORM, "TESTY SAMPLEMEN", confidence, None),
            (MEMO, "TESTY SAMPLEMAN", confidence, True),
        ]
    )
    assert value == "TESTY SAMPLEMAN"


def test_another_persons_name_never_wins_by_confidence() -> None:
    value, _ = _name(
        [(FORM, "TESTY SAMPLEMAN", 0.5, None), (MEMO, "OTHER PERSON", 1.0, True)]
    )
    assert value == "TESTY SAMPLEMAN"


def test_an_id_beside_an_address_label_is_still_the_id() -> None:
    fields = list(TEMPLATE.fields)
    label = TEMPLATE.field("address_line1").synonyms[0]  # type: ignore[union-attr]
    keys = [f.key for f in fields_for_item(label, "ABC 1234567", fields)]
    assert keys == ["voter_id"]
    for ordinary in ("12 FAKE STREET", "ABC HOUSE 1234567"):
        keys = [f.key for f in fields_for_item(label, ordinary, fields)]
        assert "voter_id" not in keys and "address_line1" in keys


def _cell(key: str, label: str, value: str, confidence: float | None) -> FieldValue:
    text = TranscribedText(
        label=label,
        value=value,
        piece=PIECE,
        second_reader_agrees=True,
        model_confidence=confidence,
    )
    saved = SavedReadings(
        file_stem="scan",
        document_id="d",
        template_id="deb_v1",
        page_count=1,
        owners=[PageOwner(page_index=0, person_index=0)],
        pages=[SavedPage(index=0, page_type=REPORT, texts=[text])],
    )
    return rebuild(saved, TEMPLATE, config_hash="c", by_rule=True).rows[0][key]


def test_an_unsure_model_or_an_empty_check_is_never_confirmed() -> None:
    name = ("customer_name", "Applicant Name", "TESTY SAMPLEMAN")
    assert _cell(*name, 0.99).status is FieldStatus.CONFIRMED
    assert _cell(*name, None).status is FieldStatus.CONFIRMED
    assert _cell(*name, 0.6).status is FieldStatus.NEEDS_REVIEW
    spec = TEMPLATE.field("business_type")
    assert spec is not None
    label = spec.synonyms[0] if spec.synonyms else spec.excel_header
    cell = _cell("business_type", label, "FAKE SHOP", 0.99)
    assert cell.value and cell.status is FieldStatus.NEEDS_REVIEW


def test_the_client_hands_the_scores_on(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = {
        "choices": [
            {
                "message": {"content": REPLY},
                "finish_reason": "stop",
                "logprobs": {"content": [{"token": REPLY, "logprob": -0.1}]},
            }
        ]
    }

    def reply(_remote: object, payload: dict[str, Any], *, timeout_s: float) -> Any:
        assert payload["logprobs"] is True
        return 200, json.dumps(answer)

    monkeypatch.setattr(local_client, "post_chat", reply)
    client = local_client.LocalDocumentVlmClient(
        "http://127.0.0.1:9", model="m", path="/v1/chat/completions"
    )
    monkeypatch.setattr(client, "_remote", RemoteLlm("https://x.invalid", "m", "k"))
    completion = client.complete_structured(
        [{"role": "user", "content": "x"}], image=None, schema={}, token_scores=True
    )
    item = parse_answers(completion.text, completion.tokens)[0][0]
    assert item.confidence == pytest.approx(math.exp(-0.1))
