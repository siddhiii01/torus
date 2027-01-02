"""Runs shown in the UI: finished runs found on disk, and uploads run from here."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import openpyxl
import pymupdf
import yaml

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_ID = "deb_v1"


@dataclass(frozen=True)
class Method:
    """One way of running a PDF, chosen for each upload."""

    title: str
    about: str
    options: tuple[str, ...]
    result: str  # ending of the Excel it makes
    steps: tuple[tuple[float, str], ...]  # Torus step number, words for it


_FIRST_STEPS = ((1, "Load the PDF"), (2, "Clean the pages"), (3, "Find the page types"))
DEB, DEB_ONCE, DEB_TWICE, ALL = "deb", "deb_once", "deb_twice", "all"
SECOND_LOOK = 5.5  # Torus gives it no number of its own; it comes after step 5
_DEB_STEPS = (
    *_FIRST_STEPS,
    (4, "Find the fields"),
    (5, "Read the values"),
    (6, "Place values in the DEB columns"),
    (7, "Write the Excel"),
)
METHODS = {
    DEB: Method(
        title="DEB 73 fields",
        about="Finds the 73 DEB fields in the PDF.",
        options=("--ask-fields",),
        result="output.xlsx",
        steps=_DEB_STEPS,
    ),
    DEB_ONCE: Method(
        title="DEB 73 fields, no second look",
        about="Short prompts. Each page is read once, so it is faster.",
        options=("--ask-fields", "--short-prompts"),
        result="output.xlsx",
        steps=_DEB_STEPS,
    ),
    DEB_TWICE: Method(
        title="DEB 73 fields + second look",
        about="The same, and short prompts, and doubtful values are read once more.",
        options=("--ask-fields", "--second-look"),
        result="output.xlsx",
        steps=(
            *_DEB_STEPS[:5],
            (SECOND_LOOK, "Second look at unsure values"),
            *_DEB_STEPS[5:],
        ),
    ),
    ALL: Method(
        title="All fields",
        about="Copies every label and value from every page and stops there.",
        options=("--all-fields",),
        result="all_fields.xlsx",
        steps=(
            *_FIRST_STEPS,
            (4, "Read every label and value"),
            (7, "Write the Excel"),
        ),
    ),
}
# PDFs run at the same time. Each one is a separate Torus process.
PARALLEL_RUNS = 2
STATE_FILE = "run.json"
CONSOLE_FILE = "console.txt"
STOPPED = "You stopped this run."
HIDDEN_FILE = "hidden.json"

# "Torus Columns" outcome -> status used by the page.
OUTCOMES = {
    "VALUE": "confirmed",
    "REVIEW": "check",
    "NOT FOUND IN PDF": "missing",
    "CLIENT DATA NEEDED": "client",
    "ON THE FILE'S FIRST ROW": "first_row",
}
_STEP = re.compile(r"\bSTEP (\d)/7\b")
_CLEANED = re.compile(r": cleaned page (\d+)/(\d+)")
_PAGE_DONE = re.compile(r": page (\d+)/(\d+) done\b")
_LOOKED = re.compile(r": second look: (\d+)/(\d+) page\(s\) done\b")
_EVIDENCE_PAGE = re.compile(r"\bp(\d+) \[")
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# PyMuPDF must not be used by two threads at once.
_pdf_lock = threading.Lock()


class UiError(Exception):
    """A problem to show to the person using the page."""


@dataclass
class Run:
    id: str
    name: str
    pdf: Path
    folder: Path
    state: str  # queued | running | done | failed
    when: float
    document: str
    message: str = ""
    method: str = DEB

    @property
    def result(self) -> Path:
        return self.output(METHODS[self.method].result)

    def output(self, ending: str) -> Path:
        return self.folder / f"{self.name}_{ending}"


def safe_stem(file_name: str) -> str:
    """The name is kept: Torus takes the account number from it."""
    base = _UNSAFE.sub("_", re.split(r"[/\\]", file_name)[-1])
    stem = re.sub(r"\.pdf$", "", base, flags=re.IGNORECASE).strip(" .")[:100]
    return stem.rstrip(" .") or "document"


def read_progress(log: str) -> dict[str, Any]:
    """Where a run is, from the numbered steps in its log."""
    step: float = 0
    cleaned, read, total, looked, to_look = 0, 0, 0, 0, 0
    for line in log.splitlines():
        if match := _STEP.search(line):
            step = max(step, int(match[1]))
        elif match := _CLEANED.search(line):
            cleaned, total = int(match[1]), int(match[2])
        elif match := _PAGE_DONE.search(line):
            read, total = int(match[1]), int(match[2])
        elif match := _LOOKED.search(line):
            step = max(step, SECOND_LOOK)
            looked, to_look = int(match[1]), int(match[2])
    return {
        "step": step,
        "cleaned": cleaned,
        "read": read,
        "pages": total,
        "looked": looked,
        "to_look": to_look,
    }


def read_fields(workbook: Path) -> list[dict[str, Any]]:
    """Every template column of every row, with its page and status."""
    book = openpyxl.load_workbook(io.BytesIO(workbook.read_bytes()), data_only=True)
    try:
        sheet = book.worksheets[0]
        headers = [str(cell.value or "").strip() for cell in sheet[1]]
        evidence: dict[str, tuple[Any, ...]] = {}
        if "torus_evidence" in book.sheetnames:
            for row in book["torus_evidence"].iter_rows(min_row=2, values_only=True):
                evidence[str(row[5])] = row
        outcomes: dict[tuple[int, int], str] = {}
        if "Torus Columns" in book.sheetnames:
            for row in book["Torus Columns"].iter_rows(min_row=2, values_only=True):
                if row[0] is not None and row[1] is not None:
                    outcomes[int(row[0]), int(row[1])] = str(row[3])
        numbers = sorted({row for row, _ in outcomes}) or [
            row
            for row in range(2, sheet.max_row + 1)
            if any(cell.value is not None for cell in sheet[row])
        ]
        rows = []
        for number in numbers:
            fields = []
            for column, header in enumerate(headers, start=1):
                cell = sheet.cell(number, column)
                proof = evidence.get(cell.coordinate)
                value = "" if cell.value is None else str(cell.value)
                page = _EVIDENCE_PAGE.search(str(proof[11] or "")) if proof else None
                outcome = OUTCOMES.get(outcomes.get((number, column), ""))
                fields.append(
                    {
                        "no": column,
                        "key": proof[2] if proof else None,
                        "name": header,
                        "value": value,
                        "page": int(page[1]) if page and value else None,
                        "status": outcome or ("check" if value else "missing"),
                    }
                )
            rows.append({"excel_row": number, "fields": fields})
        return rows
    finally:
        book.close()


@lru_cache(maxsize=1)
def _worked_out_columns() -> frozenset[str]:
    """Columns filled by a rule, such as the page count: no reading, no confidence."""
    path = REPO / "config" / "templates" / f"{TEMPLATE_ID}.yaml"
    fields = yaml.safe_load(path.read_text(encoding="utf-8"))["fields"]
    return frozenset(f["key"] for f in fields if f.get("derived"))


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def confidence_of(value: str, key: str, texts: list[dict[str, Any]]) -> float | None:
    """The model's confidence in a value, from the answers read on its page.

    A value put together from several answers is as sure as the weakest of them.
    """
    wanted = _plain(value)
    known = [
        (_plain(text["value"]), text.get("asked_field"), text["model_confidence"])
        for text in texts
        if text.get("model_confidence") is not None and _plain(text["value"])
    ]
    exact = [(field, sure) for read, field, sure in known if read == wanted]
    if exact:
        return max([sure for f, sure in exact if f == key] or [s for _, s in exact])
    own = [(read, sure) for read, field, sure in known if field == key]
    parts = [sure for read, sure in own if read in wanted]
    around = [sure for read, sure in own if wanted in read]
    if parts:
        return min(parts)
    return max(around) if around else None


def read_result(run: Run) -> list[dict[str, Any]]:
    """The template columns of a run, each with the confidence of its value."""
    rows = read_fields(run.result)
    path = run.output("readings.json")
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pages = {page["index"] + 1: page["texts"] for page in saved.get("pages", [])}
    for field in (field for row in rows for field in row["fields"]):
        value, key = field["value"], field["key"]
        texts = pages.get(field["page"], [])
        ruled = not value or key in _worked_out_columns()
        field["confidence"] = None if ruled else confidence_of(value, key, texts)
    return rows


def read_all_fields(workbook: Path) -> dict[str, list[dict[str, Any]]]:
    """Every label and value of an all-fields run, and the labels left empty."""
    book = openpyxl.load_workbook(io.BytesIO(workbook.read_bytes()), read_only=True)
    try:
        values, empty = (
            list(sheet.iter_rows(min_row=2, values_only=True))
            for sheet in book.worksheets[:2]
        )
    finally:
        book.close()

    def record(row: tuple[Any, ...]) -> dict[str, Any]:
        page, page_type, section, label = row[:4]
        return {
            "page": page,
            "page_type": page_type or "",
            "section": section or "",
            "label": label or "",
        }

    return {
        "fields": [
            {
                **record(row),
                "value": "" if row[4] is None else str(row[4]),
                "confidence": row[5],
            }
            for row in values
        ],
        "empty": [record(row) for row in empty],
    }


def page_sizes(pdf: Path) -> list[tuple[int, int]]:
    return _page_sizes(pdf, pdf.stat().st_mtime_ns)


@lru_cache(maxsize=256)
def _page_sizes(pdf: Path, _changed: int) -> list[tuple[int, int]]:
    with _pdf_lock, pymupdf.open(pdf) as document:
        return [(round(p.rect.width), round(p.rect.height)) for p in document]


@lru_cache(maxsize=64)
def _page_image(pdf: Path, _changed: int, index: int, width: int) -> bytes:
    with _pdf_lock, pymupdf.open(pdf) as document:
        page = document[index]
        zoom = width / max(page.rect.width, 1)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return bytes(pixmap.tobytes("jpeg", jpg_quality=82))


def page_image(pdf: Path, number: int, width: int) -> bytes:
    if not 1 <= number <= len(page_sizes(pdf)):
        raise UiError("This page does not exist.")
    return _page_image(pdf, pdf.stat().st_mtime_ns, number - 1, width)


@lru_cache(maxsize=512)
def _file_hash(path: Path, _changed: int) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_command(pdf: Path, folder: Path, resume: bool, method: str) -> list[str]:
    command = [sys.executable, "-m", "torus", "run", str(pdf), "--out", str(folder)]
    command += ["--template", TEMPLATE_ID, *METHODS[method].options]
    return [*command, *(["--resume"] if resume else [])]


class RunStore:
    """Finds runs and runs uploads, a few at a time."""

    def __init__(
        self,
        workspace: Path,
        uploads: Path,
        command: Callable[[Path, Path, bool, str], list[str]] = run_command,
    ) -> None:
        self.workspace = workspace
        self.uploads = uploads
        self._command = command
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._queue: deque[tuple[str, bool]] = deque()
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._stopping: set[str] = set()
        self._closed = False
        uploads.mkdir(parents=True, exist_ok=True)
        for run in self._uploaded():
            if run.state in {"queued", "running"}:
                self._save(run, "failed", "The UI was closed before this run finished.")
        self._workers = [
            threading.Thread(target=self._work, daemon=True)
            for _ in range(PARALLEL_RUNS)
        ]
        for worker in self._workers:
            worker.start()

    # --- finding runs -------------------------------------------------------

    def _uploaded(self) -> list[Run]:
        runs = []
        for path in self.uploads.glob(f"*/{STATE_FILE}"):
            data = json.loads(path.read_text(encoding="utf-8"))
            pdf = path.parent / f"{data['name']}.pdf"
            if pdf.is_file():
                runs.append(
                    Run(id=path.parent.name, pdf=pdf, folder=path.parent, **data)
                )
        return runs

    def _earlier(self) -> list[Run]:
        """Finished command-line runs: ``output*`` folders beside the repo."""
        runs = []
        for stages in self.workspace.glob("output*/*_stages.json"):
            name = stages.name.removesuffix("_stages.json")
            pdf = self.workspace / "input" / f"{name}.pdf"
            if (
                not pdf.is_file()
                or not (stages.parent / f"{name}_output.xlsx").is_file()
            ):
                continue
            runs.append(
                Run(
                    id=hashlib.sha256(str(stages).encode()).hexdigest()[:16],
                    name=name,
                    pdf=pdf,
                    folder=stages.parent,
                    state="done",
                    when=stages.stat().st_mtime,
                    document=_file_hash(pdf, pdf.stat().st_mtime_ns),
                )
            )
        return runs

    def all(self) -> list[Run]:
        with self._lock:
            return sorted(
                self._uploaded() + self._earlier(), key=lambda r: r.when, reverse=True
            )

    def _hidden(self) -> dict[str, float]:
        """PDF hash -> earlier runs up to this time are not listed any more."""
        path = self.uploads / HIDDEN_FILE
        if not path.is_file():
            return {}
        data: dict[str, float] = json.loads(path.read_text(encoding="utf-8"))
        return data

    def table(self) -> list[Run]:
        """Every uploaded run, and the newest command-line run of each PDF."""
        seen: set[str] = set()
        hidden = self._hidden()
        lines = []
        for run in self.all():
            if run.folder.parent != self.uploads:
                if run.document in seen or run.when <= hidden.get(run.document, 0.0):
                    continue
                seen.add(run.document)
            lines.append(run)
        return lines

    def get(self, run_id: str) -> Run:
        for run in self.all():
            if run.id == run_id:
                return run
        raise UiError("This run was not found.")

    def progress(self, run: Run) -> dict[str, Any]:
        log = run.output("logs.txt")
        text = (
            log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        )
        return read_progress(text)

    # --- running uploads ----------------------------------------------------

    def _save(self, run: Run, state: str, message: str = "") -> None:
        with self._lock:
            run.state, run.message, run.when = (
                state,
                message,
                datetime.now().timestamp(),
            )
            data = {
                "name": run.name,
                "state": state,
                "when": run.when,
                "document": run.document,
                "message": message,
                "method": run.method,
            }
            path = run.folder / STATE_FILE
            fresh = path.with_suffix(".tmp")
            fresh.write_text(json.dumps(data), encoding="utf-8")
            os.replace(fresh, path)

    def add(self, file_name: str, content: bytes, method: str = DEB) -> Run:
        if method not in METHODS:
            raise UiError("Choose how the PDF should be read.")
        try:
            with _pdf_lock, pymupdf.open(stream=content, filetype="pdf") as document:
                if document.needs_pass:
                    raise UiError("This PDF has a password. Remove it and try again.")
                pages = document.page_count
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise UiError("This file is not a PDF that can be opened.") from exc
        if not pages:
            raise UiError("This PDF has no pages.")
        name = safe_stem(file_name)
        digest = hashlib.sha256(content).hexdigest()
        return self._add_new(name, digest, content, method)

    def _add_new(self, name: str, digest: str, content: bytes, method: str) -> Run:
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        folder = self.uploads / run_id
        folder.mkdir()
        pdf = folder / f"{name}.pdf"
        pdf.write_bytes(content)
        run = Run(run_id, name, pdf, folder, "queued", 0.0, digest, method=method)
        self._enqueue(run, resume=False)
        return run

    def retry(self, run_id: str) -> Run:
        with self._lock:
            run = self.get(run_id)
            if run.state != "failed":
                raise UiError("Only a run that stopped can be started again.")
            self._enqueue(run, resume=True)
            return run

    def stop(self, run_id: str) -> Run:
        """End a run. The pages read so far are kept for "Run again"."""
        with self._lock:
            run = self.get(run_id)
            if run.state == "queued":
                self._queue = deque(item for item in self._queue if item[0] != run_id)
                self._save(run, "failed", STOPPED)
            elif run.state == "running":
                self._stopping.add(run_id)
                if run_id in self._processes:
                    self._processes[run_id].terminate()
            else:
                raise UiError("This run is not going on.")
            return run

    def _enqueue(self, run: Run, *, resume: bool) -> None:
        with self._wake:
            # The old log would show the progress of the run that stopped.
            run.output("logs.txt").unlink(missing_ok=True)
            self._save(run, "queued")
            self._queue.append((run.id, resume))
            self._wake.notify()

    def _work(self) -> None:
        while True:
            with self._wake:
                while not self._queue and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                run_id, resume = self._queue.popleft()
                run = self.get(run_id)
                self._save(run, "running")
            try:
                code = self._execute(run, resume)
                done = code == 0 and run.result.is_file()
                message = "" if done else self._reason(run, code)
            except OSError as exc:
                done, message = False, f"Torus could not start ({type(exc).__name__})."
            with self._lock:
                self._processes.pop(run_id, None)
                if run_id in self._stopping:
                    self._stopping.discard(run_id)
                    message = "" if done else STOPPED
                if self._closed:
                    return
                self._save(run, "done" if done else "failed", message)

    def _execute(self, run: Run, resume: bool) -> int:
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        paths = [str(REPO / "src"), os.environ.get("PYTHONPATH", "")]
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        with (run.folder / CONSOLE_FILE).open("wb") as console:
            process = subprocess.Popen(
                self._command(run.pdf, run.folder, resume, run.method),
                cwd=REPO,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=console,
                stderr=subprocess.STDOUT,
            )
            with self._lock:
                self._processes[run.id] = process
                if self._closed or run.id in self._stopping:
                    process.terminate()
            return process.wait()

    @staticmethod
    def _reason(run: Run, code: int) -> str:
        text = (run.folder / CONSOLE_FILE).read_text(encoding="utf-8", errors="replace")
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith(("torus run:", "failed:")):
                return line[:300]
        return f"Torus stopped with code {code}. See {CONSOLE_FILE} in the run folder."

    def close(self) -> None:
        with self._wake:
            self._closed = True
            for process in self._processes.values():
                process.terminate()
            self._wake.notify_all()

    # --- deleting -----------------------------------------------------------

    def delete(self, run_id: str) -> None:
        """Take a line off the table; other runs of the same PDF stay.

        Uploads are erased. Runs made on the command line are only hidden: their
        files belong to the person's own ``output*`` folders.
        """
        with self._lock:
            run = self.get(run_id)
            if run.state in {"queued", "running"}:
                raise UiError("This PDF is still being run. Delete it afterwards.")
            if run.folder.parent == self.uploads:
                self._erase(run.folder)
            else:  # this line stands for the older command-line runs too
                hidden = {**self._hidden(), run.document: run.when}
                path = self.uploads / HIDDEN_FILE
                fresh = path.with_suffix(".tmp")
                fresh.write_text(json.dumps(hidden), encoding="utf-8")
                os.replace(fresh, path)

    def _erase(self, folder: Path) -> None:
        if folder.parent != self.uploads:
            raise UiError("Only uploaded PDFs can be erased.")
        # Renaming fails while a file inside is open, so nothing is half deleted.
        going = folder.with_name(f"deleting-{folder.name}")
        for attempt in range(5):
            try:
                folder.rename(going)
                break
            except PermissionError as exc:
                if attempt == 4:
                    raise UiError(
                        "A file of this run is open. Close it and delete again."
                    ) from exc
                time.sleep(0.2)
        (going / STATE_FILE).unlink()
        shutil.rmtree(going)

    # --- downloads ----------------------------------------------------------

    def as_json(self, run: Run) -> bytes:
        data: dict[str, Any] = {"file": run.pdf.name, "method": run.method}
        if run.method == ALL:
            data |= read_all_fields(run.result)
        else:
            data |= {"template": TEMPLATE_ID, "rows": read_result(run)}
        return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")

    def as_zip(self, run: Run) -> bytes:
        target = io.BytesIO()
        with zipfile.ZipFile(
            target, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False
        ) as archive:
            archive.write(run.pdf, run.pdf.name)
            archive.writestr(f"{run.name}.json", self.as_json(run))
            others = ("readings.json", "stages.json", "logs.txt")
            for path in (run.result, *map(run.output, others)):
                if path.is_file():
                    archive.write(path, path.name)
        return target.getvalue()
