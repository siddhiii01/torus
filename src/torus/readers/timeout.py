"""Wall-clock timeout around a reader call (soft-fail, never crash)."""

from __future__ import annotations

from collections.abc import Callable
from queue import Empty, SimpleQueue
from threading import Thread
from typing import cast


def run_with_timeout[T](
    fn: Callable[[], T],
    *,
    timeout_s: float,
) -> T:
    """Run ``fn`` in a worker thread; raise ``TimeoutError`` on deadline.

    Stuck native code may keep the worker alive after the timeout; the caller
    should treat the call as failed and continue the pipeline.
    """
    if timeout_s <= 0:
        msg = f"timeout_s must be > 0, got {timeout_s}"
        raise ValueError(msg)
    done: SimpleQueue[tuple[T | None, BaseException | None]] = SimpleQueue()

    def work() -> None:
        try:
            done.put((fn(), None))
        except BaseException as exc:  # noqa: BLE001 - handed to the caller below
            done.put((None, exc))

    # Not a thread pool: leaving a pool waits for the stuck call to finish.
    Thread(target=work, name="reader-call", daemon=True).start()
    try:
        result, error = done.get(timeout=timeout_s)
    except Empty:
        raise TimeoutError(f"reader call exceeded {timeout_s:.3f}s") from None
    if error is not None:
        raise error
    return cast(T, result)
