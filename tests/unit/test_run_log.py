"""Step log: readable console, complete file, model requests included."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from torus.run_log import RunLog


def test_console_is_readable_and_file_is_complete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "new" / "result.log"
    logger = logging.getLogger("torus.core.remote_llm")
    before = (logger.level, logger.propagate, list(logger.handlers))
    with RunLog(path, ["a.pdf"]) as log:
        log("a.pdf: STEP 1/7 LOAD: reading the file")
        log("a.pdf: page 1: value_box field=x bbox=(0,0,1,1)")
        logger.info("Gemma replied: HTTP 200 in 1.0s")
    assert (logger.level, logger.propagate, list(logger.handlers)) == before

    console = capsys.readouterr().err
    assert " STEP 1/7 LOAD" in console and "a.pdf" not in console
    assert "Gemma replied: HTTP 200" in console
    assert "value_box" not in console
    saved = path.read_text(encoding="utf-8")
    assert "value_box field=x" in saved and "Gemma replied" in saved
