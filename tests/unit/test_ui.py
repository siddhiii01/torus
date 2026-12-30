"""The local web page: finding runs, running uploads and serving results."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import openpyxl
import pymupdf
import pytest
from ui.server import UiServer
from ui.store import (
    AlreadyRunError,
    Run,
    RunStore,
    UiError,
    read_fields,
    read_progress,
    safe_stem,
)


def _pdf(text: str = "synthetic") -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    data = bytes(document.tobytes())
    document.close()
    return data


def _workbook(path: Path) -> None:
    book = openpyxl.Workbook()
    book.active.append(["Lan", "Name", "Lan"])
    book.active.append(["001", "SYNTHETIC NAME", None])
    evidence = book.create_sheet("torus_evidence")
    evidence.append(["h"] * 13)
    evidence.append(
        ["d", 2, "name", "Name", None, "B2", "SYNTHETIC NAME", "needs_review"]
        + ["0", "written", "", "p4 [0.0,0.1,1.0,0.2] region", None]
    )
    columns = book.create_sheet("Torus Columns")
    columns.append(["Excel row", "Column", "Excel header", "Outcome", "Reason"])
    columns.append([2, 1, "Lan", "VALUE", None])
    columns.append([2, 2, "Name", "REVIEW", None])
    columns.append([2, 3, "Lan", "NOT FOUND IN PDF", None])
    book.save(path)


def _finished_run(workspace: Path, folder: str, name: str, when: float) -> None:
    (workspace / "input").mkdir(exist_ok=True)
    (workspace / "input" / f"{name}.pdf").write_bytes(_pdf(name))
    out = workspace / folder
    out.mkdir(exist_ok=True)
    _workbook(out / f"{name}_output.xlsx")
    stages = out / f"{name}_stages.json"
    stages.write_text("{}", encoding="utf-8")
    os.utime(stages, (when, when))


def _engine(script: str) -> Callable[[Path, Path, bool], list[str]]:
    def command(pdf: Path, folder: Path, resume: bool) -> list[str]:
        return [sys.executable, "-c", script, str(folder / pdf.stem), str(resume)]

    return command


GOOD = "import sys; open(sys.argv[1] + '_output.xlsx', 'wb').close()"
BAD = "import sys; print('torus run: no model'); sys.exit(1)"


def _wait(store: RunStore, run_id: str) -> Run:
    end = time.monotonic() + 20
    while time.monotonic() < end:
        run = store.get(run_id)
        if run.state in {"done", "failed"}:
            return run
        time.sleep(0.02)
    raise AssertionError("the run did not finish")


@pytest.fixture
def make_store(tmp_path: Path) -> Iterator[Callable[[str], RunStore]]:
    stores: list[RunStore] = []

    def make(script: str = GOOD) -> RunStore:
        stores.append(RunStore(tmp_path, tmp_path / "ui", _engine(script)))
        return stores[-1]

    yield make
    for store in stores:
        store.close()


def test_file_name_is_kept_but_cannot_leave_the_folder() -> None:
    assert safe_stem("123456789.PDF") == "123456789"
    assert safe_stem("..\\..\\a/b:c.pdf") == "b_c"
    assert safe_stem("...pdf") == "document"


def test_progress_follows_the_log_and_never_goes_back() -> None:
    log = (
        "10:00:00 file 1: STEP 2/7 CLEAN: x\n"
        "10:00:01 file 1: cleaned page 3/3\n"
        "10:00:02 file 1: STEP 5/7 READ VALUES: page 1, 2 located value(s)\n"
        "10:00:03 file 1: page 1/3 done (6s)\n"
        "10:00:04 file 1: STEP 4/7 FIND FIELDS: page 2, looking\n"
    )
    assert read_progress(log) == {"step": 5, "cleaned": 3, "read": 1, "pages": 3}
    assert read_progress("")["step"] == 0


def test_every_column_is_listed_even_with_equal_headers(tmp_path: Path) -> None:
    _workbook(tmp_path / "w.xlsx")
    [row] = read_fields(tmp_path / "w.xlsx")
    assert [(f["no"], f["name"], f["value"]) for f in row["fields"]] == [
        (1, "Lan", "001"),
        (2, "Name", "SYNTHETIC NAME"),
        (3, "Lan", ""),
    ]
    assert [f["status"] for f in row["fields"]] == ["confirmed", "check", "missing"]
    assert [f["page"] for f in row["fields"]] == [None, 4, None]


def test_table_shows_the_newest_run_of_each_pdf(
    tmp_path: Path, make_store: Callable[..., RunStore]
) -> None:
    _finished_run(tmp_path, "output_a", "one", 1000)
    _finished_run(tmp_path, "output_b", "one", 2000)
    _finished_run(tmp_path, "output_a", "two", 1500)
    # A rebuilt workbook has no stages file and is not a run.
    _workbook(tmp_path / "output_b" / "two_output.xlsx")
    lines = make_store().table()
    assert [(r.name, r.folder.name) for r in lines] == [
        ("one", "output_b"),
        ("two", "output_a"),
    ]


def test_the_same_file_is_not_run_twice(
    tmp_path: Path, make_store: Callable[..., RunStore]
) -> None:
    _finished_run(tmp_path, "output_a", "one", 1000)
    store = make_store()
    [earlier] = store.table()
    same = (tmp_path / "input" / "one.pdf").read_bytes()
    run = _wait(store, store.add("new.pdf", _pdf("new")).id)
    for name, content, known in (
        ("one.pdf", same, earlier.id),
        ("other name.pdf", same, earlier.id),
        ("ONE.PDF", _pdf("other content"), earlier.id),
        ("new.pdf", _pdf("changed"), run.id),
    ):
        with pytest.raises(AlreadyRunError) as refused:
            store.add(name, content)
        assert refused.value.run_id == known
    assert len(list(store.uploads.glob("*/run.json"))) == 1
    store.delete(earlier.id)
    assert _wait(store, store.add("one.pdf", same).id).state == "done"


def test_failed_run_says_why_and_can_continue(
    make_store: Callable[..., RunStore],
) -> None:
    store = make_store(BAD)
    run = _wait(store, store.add("a.pdf", _pdf()).id)
    assert (run.state, run.message) == ("failed", "torus run: no model")
    store._command = _engine("import sys; assert sys.argv[2] == 'True'; " + GOOD)
    store.retry(run.id)
    assert _wait(store, run.id).state == "done"
    with pytest.raises(UiError):
        store.retry(run.id)


def test_run_cut_off_by_closing_is_shown_as_stopped(
    make_store: Callable[..., RunStore],
) -> None:
    store = make_store("import time; time.sleep(60)")
    run = store.add("a.pdf", _pdf())
    while store.get(run.id).state != "running" or store._process is None:
        time.sleep(0.02)
    store.close()
    store._worker.join(20)
    assert not store._worker.is_alive()
    assert make_store().get(run.id).state == "failed"


def test_delete_erases_uploads_but_keeps_command_line_files(
    tmp_path: Path, make_store: Callable[..., RunStore]
) -> None:
    store = make_store()
    content = _pdf("one")
    upload = _wait(store, store.add("one.pdf", content).id)
    _finished_run(tmp_path, "output_a", "one", 1000)
    (tmp_path / "input" / "one.pdf").write_bytes(content)
    _finished_run(tmp_path, "output_a", "two", 1500)
    store.delete(upload.id)
    # No older run of the deleted PDF comes back, and other PDFs stay.
    assert [line.name for line in store.table()] == ["two"]
    assert not upload.folder.exists()
    assert (tmp_path / "output_a" / "one_output.xlsx").is_file()
    assert (tmp_path / "input" / "one.pdf").is_file()
    # Running it again brings it back.
    again = _wait(store, store.add("one.pdf", content).id)
    assert [line.id for line in store.table()][0] == again.id


def test_deleting_a_failed_run_keeps_the_finished_one(
    tmp_path: Path, make_store: Callable[..., RunStore]
) -> None:
    store = make_store(BAD)
    content = _pdf("one")
    failed = _wait(store, store.add("one.pdf", content).id)
    _finished_run(tmp_path, "output_a", "one", 1000)
    (tmp_path / "input" / "one.pdf").write_bytes(content)
    assert len(store.table()) == 2
    store.delete(failed.id)
    assert [line.state for line in store.table()] == ["done"]


def test_a_run_in_progress_cannot_be_deleted(
    make_store: Callable[..., RunStore],
) -> None:
    store = make_store("import time; time.sleep(60)")
    run = store.add("a.pdf", _pdf())
    with pytest.raises(UiError):
        store.delete(run.id)
    assert run.pdf.is_file()


def test_not_a_pdf_is_refused(make_store: Callable[..., RunStore]) -> None:
    with pytest.raises(UiError):
        make_store().add("a.pdf", b"hello")


@pytest.fixture
def site(
    tmp_path: Path, make_store: Callable[..., RunStore]
) -> Iterator[Callable[..., Any]]:
    _finished_run(tmp_path, "output_a", "one", 1000)
    server = UiServer(0, make_store())
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        method: str | None = None,
    ) -> tuple[int, bytes]:
        address = f"http://127.0.0.1:{server.server_address[1]}{path}"
        request = urllib.request.Request(address, body, headers or {}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=20) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    yield call
    server.shutdown()
    server.server_close()


def test_site_serves_results_and_downloads(site: Callable[..., Any]) -> None:
    [run] = json.loads(site("/api/runs")[1])
    base = f"/api/runs/{run['id']}"
    assert site("/")[0] == 200
    assert json.loads(site(base)[1])["pages"] == 1
    assert len(json.loads(site(f"{base}/fields")[1])[0]["fields"]) == 3
    assert site(f"{base}/page/1?w=100")[1][:2] == b"\xff\xd8"
    assert site(f"{base}/page/2")[0] == 400
    assert json.loads(site(f"{base}/download/json")[1])["file"] == "one.pdf"
    assert site(f"{base}/download/pdf")[1][:4] == b"%PDF"
    names = zipfile.ZipFile(BytesIO(site(f"{base}/download/all")[1])).namelist()
    assert set(names) == {
        "one.pdf",
        "one.json",
        "one_output.xlsx",
        "one_stages.json",
    }


def test_site_refuses_other_sites_and_unknown_paths(site: Callable[..., Any]) -> None:
    assert site("/api/runs", b"x")[0] == 403
    assert site("/api/runs", headers={"Host": "evil.example"})[0] == 403
    assert site("/../store.py")[0] == 404
    assert site("/api/runs/nope")[0] == 400


def test_delete_over_http_needs_the_page(site: Callable[..., Any]) -> None:
    [run] = json.loads(site("/api/runs")[1])
    path = f"/api/runs/{run['id']}"
    assert site(path, method="DELETE")[0] == 403
    assert site(path, headers={"X-Torus-UI": "1"}, method="DELETE")[0] == 200
    assert json.loads(site("/api/runs")[1]) == []


def test_upload_over_http(site: Callable[..., Any]) -> None:
    headers = {"X-Torus-UI": "1", "X-File-Name": "my%20file.pdf"}
    status, body = site("/api/runs", _pdf("other"), headers)
    assert (status, json.loads(body)["name"]) == (201, "my file")
    status, again = site("/api/runs", _pdf("other"), headers)
    assert (status, json.loads(again)["run"]) == (409, json.loads(body)["id"])
