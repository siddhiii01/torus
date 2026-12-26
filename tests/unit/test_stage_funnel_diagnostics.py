from __future__ import annotations

import logging

from torus.logging import get_logger
from torus.service.diagnostics import StageFunnel, funnel_table


def test_funnel_counts_survivors_and_zero_word_page_types(
    caplog: logging.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="torus.service.diagnostics")
    funnel = StageFunnel()
    funnel.page(
        page_index=0,
        rendered=True,
        blank_skipped=False,
        page_type="application",
        orientation_applied=False,
        ocr_attempted=True,
        ocr_completed=True,
        ocr_word_count=0,
    )
    funnel.field_stage(
        file_ordinal=0,
        page_index=0,
        field_key="contact_number",
        stage="fields_considered",
        outcome="considered",
    )
    funnel.field_stage(
        file_ordinal=0,
        page_index=0,
        field_key="contact_number",
        stage="labels_matched",
        outcome="none",
    )

    assert funnel.counts()["fields_considered"] == 1
    assert funnel.counts()["labels_matched"] == 0
    assert funnel.zero_ocr_page_types() == {"application": 1}
    assert "ocr_word_count=0" in caplog.text


def test_funnel_output_and_events_never_include_text_values(
    caplog: logging.LogCaptureFixture,
) -> None:
    sentinel = "SYNTHETIC_PRIVATE_VALUE_9182"
    caplog.set_level(logging.INFO, logger="torus.service.diagnostics")
    funnel = StageFunnel()
    funnel.crop_read(
        page_index=1,
        field_key="account_number",
        outcome="null",
        duration_ms=10.0,
    )
    funnel.validator(
        page_index=1,
        field_key="account_number",
        outcome="not_run",
        passed=0,
        failed=0,
    )
    funnel.final_field(
        file_ordinal=0,
        row_index=0,
        field_key="account_number",
        status="not_found",
        has_value=False,
    )
    get_logger("torus.service.diagnostics").info("privacy_check", text=sentinel)
    rendered = funnel_table(
        funnel.counts(),
        crop_outcomes=funnel.crop_outcomes(),
        validator_outcomes=funnel.validator_outcomes(),
        rejection_counts=funnel.rejection_counts(),
    )

    assert sentinel not in caplog.text
    assert sentinel not in rendered
    assert "text='[REDACTED]'" in caplog.text
    assert "null | 1" in rendered
