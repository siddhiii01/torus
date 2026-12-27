"""Shared test setup."""

from __future__ import annotations

from pathlib import Path

import pytest

from torus.core import remote_llm


@pytest.fixture(autouse=True)
def _no_real_remote_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests must never read a developer's .env, remote model or data folder."""
    monkeypatch.delenv("TORUS_DATA_DIR", raising=False)
    monkeypatch.setenv(remote_llm.ENV_FILE_ENV, str(tmp_path / "absent.env"))
    for name in (
        remote_llm.URL_ENV,
        remote_llm.API_KEY_ENV,
        remote_llm.HEADER_ID_ENV,
        remote_llm.MODEL_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
