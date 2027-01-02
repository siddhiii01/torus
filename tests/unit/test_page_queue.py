"""The next pages are cleaned while the model reads the first ones."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event

import pytest

from torus.config import load_config
from torus.core.models import Page
from torus.service import run


def _pages(count: int) -> list[Page]:
    return [Page(index=i, width=10, height=10) for i in range(count)]


def _clean_with(monkeypatch: pytest.MonkeyPatch, clean: Callable[[Page], None]) -> None:
    monkeypatch.setattr(run, "_page_cleaner", lambda _config: clean)


def test_later_pages_are_cleaned_while_the_first_is_in_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_clean = Event()
    counts: list[int] = []

    def progress(count: int) -> None:
        counts.append(count)
        if count == 6:
            all_clean.set()

    _clean_with(monkeypatch, lambda page: None)
    with run._cleaning(_pages(6), load_config(), progress):
        # Nobody has taken a page yet, and still all six get clean: no limit.
        assert all_clean.wait(timeout=20)
    assert counts == [1, 2, 3, 4, 5, 6]


def test_a_page_is_never_handed_on_before_it_is_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second_done = Event()
    clean: set[int] = set()

    def work(page: Page) -> None:
        if page.index == 0:
            second_done.wait(timeout=20)  # page 2 is finished before page 1
        clean.add(page.index)
        if page.index == 1:
            second_done.set()

    _clean_with(monkeypatch, work)
    config = load_config()
    pre = config.pipeline.preprocess.model_copy(update={"workers": 2})
    config = config.model_copy(
        update={"pipeline": config.pipeline.model_copy(update={"preprocess": pre})}
    )
    pages = _pages(3)
    with run._cleaning(pages, config) as wait_until_clean:
        for page in pages:
            wait_until_clean(page)
            assert page.index in clean


def test_a_cleaning_error_is_raised_and_never_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def work(page: Page) -> None:
        if page.index == 1:
            raise ValueError("synthetic")

    _clean_with(monkeypatch, work)
    pages = _pages(3)
    with run._cleaning(pages, load_config()) as wait_until_clean:
        wait_until_clean(pages[0])
        with pytest.raises(ValueError, match="synthetic"):
            wait_until_clean(pages[1])


def test_stopping_early_does_not_clean_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[int] = []
    go_on = Event()

    def work(page: Page) -> None:
        started.append(page.index)
        if page.index:
            go_on.wait(timeout=0.5)

    _clean_with(monkeypatch, work)
    pages = _pages(50)
    with run._cleaning(pages, load_config()) as wait_until_clean:
        wait_until_clean(pages[0])
    assert len(started) < 10
