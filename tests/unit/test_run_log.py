"""Step log: readable console, complete file, model requests included."""

from __future__ import annotations

import csv
import logging
import re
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


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_step_gets_its_start_end_and_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter([0.0, 2.0, 5.0, 6.5, 16.5, 17.0])
    monkeypatch.setattr("torus.run_log.time.perf_counter", lambda: next(clock))
    times = tmp_path / "a_times.csv"
    log = RunLog(tmp_path / "a_logs.txt", ["123456789.pdf"], times)
    name = "123456789.pdf"
    log(f"{name}: STEP 1/7 LOAD: reading the file")  # 0.0
    log(f"{name}: loaded 2 page(s)")
    log(f"{name}: STEP 4/7 FIND FIELDS: page 1, looking for 3 field(s)")  # 2.0
    log(f"{name}: STEP 5/7 READ VALUES: page 1, 2 located value(s)")  # 5.0
    log(f"{name}: STEP 4/7 FIND FIELDS: page 2, looking for 3 field(s)")  # 6.5
    # A stopped run still shows the step it was in.
    assert (_rows(times)[-1]["Page"], _rows(times)[-1]["Finished"]) == ("2", "")
    log("STEP 7/7 WRITE EXCEL: saving the results")  # 16.5
    log.finish()  # 17.0

    rows = _rows(times)
    assert [(r["Step"], r["Name"], r["Page"], r["Seconds"]) for r in rows] == [
        ("1", "LOAD", "", "2.00"),
        ("4", "FIND FIELDS", "1", "3.00"),
        ("5", "READ VALUES", "1", "1.50"),
        ("4", "FIND FIELDS", "2", "10.00"),
        ("7", "WRITE EXCEL", "", "0.50"),
    ]
    assert all(r["Started"] and r["Finished"] for r in rows)
    assert "123456789" not in times.read_text(encoding="utf-8")
    saved = (tmp_path / "a_logs.txt").read_text(encoding="utf-8")
    assert re.search(r"step 4 FIND FIELDS: .* 13\.0s \(2 pages\)", saved)
    assert re.search(r"all steps: .* 17\.0s", saved)


def test_times_file_open_in_excel_does_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = tmp_path / "a_times.csv"
    log = RunLog(None, [], times)
    real_open = Path.open

    def locked(self: Path, *args: object, **kwargs: object) -> object:
        if self == times:
            raise PermissionError
        return real_open(self, *args, **kwargs)  # type: ignore[call-overload]

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", locked)
        log("STEP 1/7 LOAD: reading the file")
        log("STEP 2/7 CLEAN: x")
    log.finish()  # closed again: nothing was lost
    assert [r["Step"] for r in _rows(times)] == ["1", "2"]
