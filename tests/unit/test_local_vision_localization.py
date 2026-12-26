"""Synthetic tests for candidate-only local-VLM selection."""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from typing import Any

import pytest
from PIL import Image

from torus.config.schemas import FieldSpec
from torus.core.errors import ReaderError
from torus.core.models import (
    BBox,
    FieldLocalizationBatch,
    FieldLocalizationCandidate,
)
from torus.core.types import Charset, FieldType
from torus.layout.anchor import anchored_from_localization
from torus.readers.general_vlm.client import Completion
from torus.readers.general_vlm.localization import (
    build_localization_messages,
    build_page_localization_messages,
    localize_page_fields,
    page_localization_schema,
    select_localization_candidates,
)


def _candidate(
    candidate_id: str = "candidate-a",
    *,
    page_index: int = 3,
    open_cv_agreement: bool = True,
) -> FieldLocalizationCandidate:
    return FieldLocalizationCandidate(
        candidate_id=candidate_id,
        field_key="mobile_no",
        field_label="Mobile No",
        page_index=page_index,
        label_bbox=BBox(x0=0.1, y0=0.2, x1=0.25, y1=0.24),
        value_bbox=BBox(x0=0.3, y0=0.2, x1=0.7, y1=0.25),
        value="synthetic digits",
        word_match_method="matched_exact",
        word_match_score=1.0,
        open_cv_agreement=open_cv_agreement,
    )


class _FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[Any, Image.Image, dict[str, Any]]] = []

    def complete_structured(
        self,
        messages: Any,
        *,
        image: Image.Image | None,
        schema: dict[str, Any],
    ) -> Completion:
        assert image is not None
        self.calls.append((messages, image, schema))
        return Completion(self.response)


def _run(
    client: _FakeClient,
    candidates: list[FieldLocalizationCandidate],
    *,
    cache: OrderedDict[str, FieldLocalizationBatch] | None = None,
    config_hash: str = "cfg-a",
) -> FieldLocalizationBatch:
    return select_localization_candidates(
        client,
        Image.new("RGB", (400, 200), "white"),
        candidates,
        page_index=3,
        config_hash=config_hash,
        model_id="gemma4:26b",
        cache=cache if cache is not None else OrderedDict(),
    )


def _field() -> FieldSpec:
    return FieldSpec(
        key="mobile_no",
        excel_header="Mobile Number",
        description="Synthetic phone field.",
        type=FieldType.PHONE_IN,
        charset=Charset.DIGITS,
        synonyms=["Mobile No"],
    )


def test_page_localizer_asks_gemma_to_propose_boxes_not_select_old_crops() -> None:
    field = _field()
    prompt = build_page_localization_messages([field])
    schema = page_localization_schema([field])

    assert "normalized label_bbox and value_bbox" in prompt[0]["content"]
    assert "Never guess or complete a value" in prompt[0]["content"]
    assert "Mobile No" in prompt[1]["content"]  # synonyms reach the model
    item = schema["properties"]["fields"]["items"]
    assert item["properties"]["field_key"]["enum"] == ["mobile_no"]
    assert "value" in item["required"]


def test_page_localizer_keeps_the_page_level_value() -> None:
    response = json.dumps(
        {
            "fields": [
                {
                    "field_key": "mobile_no",
                    "field_label": "Mobile No",
                    "section_id": "contact_details",
                    "value": " 0000000000 ",
                    "label_bbox": {"x0": 100, "y0": 200, "x1": 250, "y1": 240},
                    "value_bbox": {"x0": 300, "y0": 200, "x1": 700, "y1": 250},
                }
            ]
        }
    )
    result = localize_page_fields(
        _FakeClient(response),
        Image.new("RGB", (400, 200), "white"),
        [_field()],
        page_index=0,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
    )
    assert [item.value for item in result.fields] == ["0000000000"]


def test_page_localizer_treats_null_value_as_blank() -> None:
    response = json.dumps(
        {
            "fields": [
                {
                    "field_key": "mobile_no",
                    "field_label": "Mobile No",
                    "section_id": "contact_details",
                    "value": None,
                    "label_bbox": {"x0": 100, "y0": 200, "x1": 250, "y1": 240},
                    "value_bbox": {"x0": 300, "y0": 200, "x1": 700, "y1": 250},
                }
            ]
        }
    )
    result = localize_page_fields(
        _FakeClient(response),
        Image.new("RGB", (400, 200), "white"),
        [_field()],
        page_index=0,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
    )
    assert [item.value for item in result.fields] == [""]


def test_page_localizer_accepts_validated_gemma_boxes_directly() -> None:
    field = _field()
    response = json.dumps(
        {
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
    )
    client = _FakeClient(response)
    image = Image.new("RGB", (400, 200), "white")
    cache: OrderedDict[str, FieldLocalizationBatch] = OrderedDict()

    result = localize_page_fields(
        client,
        image,
        [field],
        page_index=4,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=cache,
    )

    assert len(result.fields) == 1
    localized = result.fields[0]
    assert localized.field_key == "mobile_no"
    assert localized.page_index == 4
    assert localized.method == "gemma_page_vlm"
    assert localized.value == ""
    assert localized.label_bbox == BBox(x0=0.1, y0=0.2, x1=0.25, y1=0.24)
    assert client.calls[0][1].size == image.size


def test_page_localizer_rejects_out_of_range_gemma_boxes() -> None:
    field = _field()
    response = json.dumps(
        {
            "fields": [
                {
                    "field_key": "mobile_no",
                    "field_label": "Mobile No",
                    "section_id": "contact_details",
                    "label_bbox": {
                        "x0": 100,
                        "y0": 200,
                        "x1": 1100,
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
    )

    result = localize_page_fields(
        _FakeClient(response),
        Image.new("RGB", (400, 200), "white"),
        [field],
        page_index=4,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
    )

    assert result.fields == []
    assert result.rejected_count == 1
    assert result.rejection_counts == {"out_of_bounds": 1}


def test_page_localizer_keeps_fields_whose_boxes_overlap() -> None:
    first = _field()
    second = first.model_copy(
        update={"key": "email", "excel_header": "Email", "synonyms": ["Email"]}
    )
    response = json.dumps(
        {
            "fields": [
                {
                    "field_key": "mobile_no",
                    "field_label": "Mobile No",
                    "section_id": "contact_details",
                    "label_bbox": {
                        "x0": 100,
                        "y0": 200,
                        "x1": 200,
                        "y1": 240,
                    },
                    "value_bbox": {
                        "x0": 200,
                        "y0": 200,
                        "x1": 400,
                        "y1": 250,
                    },
                },
                {
                    "field_key": "email",
                    "field_label": "Email",
                    "section_id": "contact_details",
                    "label_bbox": {
                        "x0": 350,
                        "y0": 200,
                        "x1": 500,
                        "y1": 240,
                    },
                    "value_bbox": {
                        "x0": 500,
                        "y0": 200,
                        "x1": 700,
                        "y1": 250,
                    },
                },
            ]
        }
    )

    result = localize_page_fields(
        _FakeClient(response),
        Image.new("RGB", (400, 200), "white"),
        [first, second],
        page_index=4,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
    )

    # Columns that share a printed label get overlapping boxes; both must
    # survive so each can be read and reviewed.
    assert [item.field_key for item in result.fields] == ["mobile_no", "email"]
    assert result.rejected_count == 0


def test_page_localization_logs_request_metadata_without_response_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "SYNTHETIC_GEMMA_RESPONSE_TEXT_9182"
    response = json.dumps(
        {
            "fields": [
                {
                    "field_key": "mobile_no",
                    "field_label": sentinel,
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
    )
    caplog.set_level(logging.INFO, logger="torus.readers.general_vlm.localization")

    localize_page_fields(
        _FakeClient(response),
        Image.new("RGB", (400, 200), "white"),
        [_field()],
        page_index=4,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
        configured_timeout_s=60.0,
    )

    assert sentinel not in caplog.text
    assert "gemma_localization_request" in caplog.text
    assert "model_id='gemma4:26b'" in caplog.text
    assert "image_included=True" in caplog.text
    assert "configured_timeout_s=60.0" in caplog.text
    assert "parse_outcome='success'" in caplog.text


def test_candidate_selection_logs_request_metadata_without_candidate_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "SYNTHETIC_CANDIDATE_VALUE_9182"
    candidate = _candidate()
    candidate = candidate.model_copy(
        update={"value": sentinel, "field_label": "Private synthetic label"}
    )
    caplog.set_level(logging.INFO, logger="torus.readers.general_vlm.localization")

    select_localization_candidates(
        _FakeClient(json.dumps({"selected_candidate_ids": ["candidate-a"]})),
        Image.new("RGB", (400, 200), "white"),
        [candidate],
        page_index=3,
        config_hash="cfg-a",
        model_id="gemma4:26b",
        cache=OrderedDict(),
        configured_timeout_s=60.0,
    )

    assert sentinel not in caplog.text
    assert "Private synthetic label" not in caplog.text
    assert "candidate-a" not in caplog.text
    assert "gemma_localization_request" in caplog.text
    assert "model_id='gemma4:26b'" in caplog.text
    assert "image_included=True" in caplog.text
    assert "configured_timeout_s=60.0" in caplog.text
    assert "parse_outcome='success'" in caplog.text


def test_prompt_only_requests_selection_of_existing_candidate_ids() -> None:
    prompt = build_localization_messages([_candidate()])[-1]["content"]
    assert "candidate-a" in prompt
    assert (
        "Never invent coordinates or transcribe values"
        in (build_localization_messages([_candidate()])[0]["content"])
    )
    assert "synthetic digits" not in prompt


def test_selector_maps_known_id_to_existing_candidate_without_model_boxes() -> None:
    client = _FakeClient(json.dumps({"selected_candidate_ids": ["candidate-a"]}))
    result = _run(client, [_candidate()])

    assert len(result.fields) == 1
    localized = result.fields[0]
    assert localized.field_key == "mobile_no"
    assert localized.page_index == 3
    assert localized.value == "synthetic digits"
    assert localized.method == "hybrid_word_vlm"
    assert localized.model_confidence is None
    assert localized.value_bbox == _candidate().value_bbox
    anchored = anchored_from_localization(localized)
    assert anchored.localization == localized
    assert anchored.value_region.bbox == localized.value_bbox
    assert client.calls[0][1].mode == "RGB"
    assert client.calls[0][1].size[0] < 400
    assert client.calls[0][2]["properties"]["selected_candidate_ids"]["items"][
        "enum"
    ] == ["candidate-a"]


def test_unselected_and_unknown_ids_never_create_localizations() -> None:
    client = _FakeClient(
        json.dumps({"selected_candidate_ids": ["invented", "candidate-a"]})
    )
    result = _run(
        client,
        [_candidate("candidate-a"), _candidate("candidate-b")],
    )

    assert [field.field_key for field in result.fields] == ["mobile_no"]
    assert result.fields[0].value_bbox == _candidate("candidate-a").value_bbox
    assert result.rejected_count == 2


def test_vlm_cannot_introduce_a_box_that_does_not_snap_to_a_candidate() -> None:
    result = _run(
        _FakeClient(json.dumps({"selected_candidate_ids": ["invented-box"]})),
        [_candidate()],
    )

    assert result.fields == []
    assert result.rejected_count == 2


def test_candidates_without_opencv_or_matching_page_are_not_sent() -> None:
    client = _FakeClient('{"selected_candidate_ids":[]}')
    result = _run(
        client,
        [
            _candidate("no_cv", open_cv_agreement=False),
            _candidate("other_page", page_index=2),
        ],
    )

    assert result.fields == []
    assert result.rejected_count == 2
    assert client.calls == []


def test_localization_cache_is_keyed_by_model_and_configuration() -> None:
    client = _FakeClient('{"selected_candidate_ids":["candidate-a"]}')
    cache: OrderedDict[str, FieldLocalizationBatch] = OrderedDict()

    first = _run(client, [_candidate()], cache=cache)
    cached = _run(client, [_candidate()], cache=cache)
    changed_config = _run(
        client,
        [_candidate()],
        cache=cache,
        config_hash="cfg-b",
    )

    assert client.calls and len(client.calls) == 2
    assert first.cache_hit is False
    assert cached.cache_hit is True and cached.time_ms == 0.0
    assert changed_config.cache_hit is False


def test_malformed_selection_json_is_a_reader_error() -> None:
    with pytest.raises(ReaderError, match="invalid JSON"):
        _run(_FakeClient('{"selected_candidate_ids": invalid}'), [_candidate()])


def test_page_schema_bounds_every_part_of_the_answer() -> None:
    item_schema = page_localization_schema([_field()])["properties"]["fields"]
    props = item_schema["items"]["properties"]
    assert item_schema["maxItems"] == 3
    assert props["value"]["maxLength"] > 0
    assert props["field_label"]["maxLength"] > 0
    box = props["value_bbox"]["properties"]["x0"]
    assert box == {"type": "integer", "minimum": 0, "maximum": 1000}


def test_cut_off_page_answer_is_a_clear_reader_error() -> None:
    from torus.readers.document_vlm.local_client import VlmCompletion

    class _CutOff:
        def complete_structured(self, *args: Any, **kwargs: Any) -> VlmCompletion:
            return VlmCompletion(
                text='{"fields":[{"field_key":"mob',
                done_reason="length",
                output_tokens=4096,
            )

    with pytest.raises(ReaderError, match="cut off"):
        localize_page_fields(
            _CutOff(),
            Image.new("RGB", (100, 100), "white"),
            [_field()],
            page_index=0,
            config_hash="c",
            model_id="gemma4:26b",
            cache=OrderedDict(),
        )
