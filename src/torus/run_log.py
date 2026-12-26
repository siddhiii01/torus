"""Console and file log for ``torus run``: every step, metadata only.

The console shows numbered steps and one line per model request. The log file
also keeps the technical ``key=value`` lines (boxes, votes) for debugging.
Callers pass metadata only, so neither place ever holds document text.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from types import TracebackType

_REMOTE_LOGGER = "torus.core.remote_llm"
_TECHNICAL = re.compile(r"^(page \d+: )?[a-z]+(_[a-z]+)+ .*=")


class RunLog(logging.Handler):
    """Callable progress sink that also receives the model-request log."""

    def __init__(self, path: Path | None, file_names: Collection[str]) -> None:
        super().__init__(logging.INFO)
        self.path = path
        self._prefixes = tuple(f"{name}: " for name in file_names)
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
        self(f"  {record.getMessage()}")

    def __call__(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} {message}\n")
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
