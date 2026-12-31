"""Console and file log for ``torus run``: every step, metadata only.

The console shows numbered steps and one line per model request. The log file
also keeps the technical ``key=value`` lines (boxes, votes) for debugging.
Callers pass metadata only, so neither place ever holds document text.

Every step passes through here, so this is also where its time is measured and
the tokens of its model requests are added up. The times file has one line per
step, and one per page for the steps that repeat.
"""

from __future__ import annotations

import csv
import logging
import re
import sys
import time
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from traceback import extract_tb
from types import TracebackType

_REMOTE_LOGGER = "torus.core.remote_llm"
_STEP = re.compile(r"\bSTEP (\d)/7 ([A-Z ]+):(?: page (\d+))?")
_TOKENS = ("Input tokens", "Output tokens")
_TIMES = ("Step", "Name", "Page", "Started", "Finished", "Seconds", *_TOKENS)
_USED = re.compile(r"^Gemma replied: .*, (\d+) tokens in, (\d+) out$")
_TECHNICAL = re.compile(r"^(page \d+: )?[a-z]+(_[a-z]+)+ .*=")


class RunLog(logging.Handler):
    """Callable progress sink that also receives the model-request log."""

    def __init__(
        self,
        path: Path | None,
        file_names: Collection[str],
        times_path: Path | None = None,
    ) -> None:
        super().__init__(logging.INFO)
        self.path = path
        self._times_path = times_path
        self._times: list[dict[str, str]] = []
        self._step_began = 0.0
        self._prefixes = tuple(f"{name}: " for name in file_names)
        # A file is often named after the customer's account number, so the saved
        # log says "file 1". The console keeps the name for whoever runs it.
        self._hidden = [
            (re.compile(rf"(?<![A-Za-z0-9]){re.escape(text)}(?![A-Za-z0-9])"), number)
            for number, name in enumerate(file_names, start=1)
            for text in (name, Path(name).stem)
            if len(text) >= 4  # shorter names say nothing and could be plain words
        ]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def __enter__(self) -> RunLog:
        logger = logging.getLogger(_REMOTE_LOGGER)
        self._previous = (logger.level, logger.propagate)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        logger = logging.getLogger(_REMOTE_LOGGER)
        logger.removeHandler(self)
        logger.level, logger.propagate = self._previous
        self.close()

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if self._times and (used := _USED.match(message)):
            step = self._times[-1]
            for column, count in zip(_TOKENS, used.groups(), strict=True):
                step[column] = str(int(step[column] or 0) + int(count))
        self(f"  {message}")

    def _end_step(self) -> None:
        if self._times and not self._times[-1]["Finished"]:
            seconds = time.perf_counter() - self._step_began
            self._step_began += seconds
            self._times[-1]["Finished"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            self._times[-1]["Seconds"] = f"{seconds:.2f}"

    def _start_step(self, number: str, name: str, page: str | None) -> None:
        if self._times:
            self._end_step()  # one step ends at the moment the next one starts
        else:
            self._step_began = time.perf_counter()
        started = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        self._times.append(
            dict.fromkeys(_TIMES, "")
            | {"Step": number, "Name": name, "Page": page or "", "Started": started}
        )
        self._save_times()

    def _save_times(self) -> bool:
        if self._times_path is None:
            return True
        try:
            with self._times_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, _TIMES)
                writer.writeheader()
                writer.writerows(self._times)
        except PermissionError:  # open in Excel; the next step writes it all again
            return False
        return True

    def finish(self) -> None:
        """End the last step; add the time and tokens of every step to the log."""
        if not self._times:
            return
        self._end_step()
        if not self._save_times():
            self("step times NOT saved: the times file is open in another program")

        def line(rows: list[dict[str, str]]) -> str:
            seconds = sum(float(row["Seconds"]) for row in rows)
            return f"{rows[0]['Started']} to {rows[-1]['Finished']}, {seconds:.1f}s"

        def tokens(rows: list[dict[str, str]]) -> str:
            read, written = (sum(int(r[c] or 0) for r in rows) for c in _TOKENS)
            return f", {read} tokens in, {written} out" if read else ""

        for number, name in sorted({(r["Step"], r["Name"]) for r in self._times}):
            rows = [r for r in self._times if r["Step"] == number]
            pages = f" ({len(rows)} pages)" if rows[0]["Page"] else ""
            self(f"time of step {number} {name}: {line(rows)}{pages}{tokens(rows)}")
        self(f"time of all steps: {line(self._times)}{tokens(self._times)}")

    def __call__(self, message: str) -> None:
        if step := _STEP.search(message):
            self._start_step(*step.groups())
        stamp = datetime.now().strftime("%H:%M:%S")
        if self.path is not None:
            saved = message
            for pattern, number in self._hidden:
                saved = pattern.sub(f"file {number}", saved)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} {saved}\n")
        for prefix in self._prefixes:
            if message.startswith(prefix):
                message = message.removeprefix(prefix)
                break
        if _TECHNICAL.match(message):
            return
        if not message.startswith(("STEP", "FILE", " ")):
            message = f"  {message}"
        if message.startswith(("STEP", "FILE")):
            print(file=sys.stderr)
        print(f"{stamp} {message}", file=sys.stderr, flush=True)


def crash_note(error: BaseException) -> str:
    """Where a crash happened, without its message: that can quote the document."""
    lines: list[str] = []
    current: BaseException | None = error
    while current is not None:
        lines.append(type(current).__name__)
        lines.extend(
            f"  {Path(frame.filename).name}:{frame.lineno} in {frame.name}"
            for frame in extract_tb(current.__traceback__)
        )
        current = current.__cause__ or current.__context__
    return "\n".join(lines) + "\n"
