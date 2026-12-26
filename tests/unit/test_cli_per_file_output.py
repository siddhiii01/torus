"""``torus run``: one workbook and one log per input, replaced on every run."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import torus.cli as cli
from torus.config import load_config


def _args(tmp_path: Path, out: Path) -> argparse.Namespace:
    return argparse.Namespace(
        source=tmp_path / "in", out=out, ocr_only=False, rectangles_only=False
    )


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    source = tmp_path / "in"
    source.mkdir()
    for name in ("a.pdf", "b.pdf", "b.png"):
        (source / name).write_bytes(b"x")
    seen: list[str] = []
    template = load_config().template("deb_v1")

    def fake_run(args: argparse.Namespace, log_path: Path, **_: object) -> int:
        seen.append(args.source.name)
        cli._shared_template(template, args.out.parent)
        args.out.write_text(f"run {len(seen)}")
        log_path.write_text("")
        return 0

    monkeypatch.setattr(cli, "_run_pipeline", fake_run)
    return seen


@pytest.mark.parametrize("out_name", ["out", "out/result.xlsx"])
def test_every_input_gets_its_own_files_and_reruns_replace_them(
    tmp_path: Path, calls: list[str], out_name: str
) -> None:
    for _ in range(2):
        assert cli._cmd_run(_args(tmp_path, tmp_path / out_name)) == 0
    assert calls == ["a.pdf", "b.pdf", "b.png"] * 2
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "a_logs.txt",
        "a_output.xlsx",
        "b.pdf_logs.txt",
        "b.pdf_output.xlsx",
        "b.png_logs.txt",
        "b.png_output.xlsx",
        "template.xlsx",
    ]
    assert (tmp_path / "out" / "a_output.xlsx").read_text() == "run 4"


def test_workbook_open_in_excel_is_skipped_before_any_work(
    tmp_path: Path,
    calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_output.xlsx").write_text("old")
    real_open = Path.open

    def locked(self: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        if self.name == "a_output.xlsx" and mode == "r+b":
            raise PermissionError
        return real_open(self, mode, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(Path, "open", locked)
    assert cli._cmd_run(_args(tmp_path, out)) == 1
    assert calls == ["b.pdf", "b.png"]
    assert "close it" in capsys.readouterr().err


def test_one_crashing_file_does_not_stop_the_others(
    tmp_path: Path, calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    working = cli._run_pipeline

    def crash_on_a(args: argparse.Namespace, log_path: Path, **_: object) -> int:
        if args.source.name == "a.pdf":
            raise IndexError("boom")
        return working(args, log_path)

    monkeypatch.setattr(cli, "_run_pipeline", crash_on_a)
    assert cli._cmd_run(_args(tmp_path, tmp_path / "out")) == 1
    assert calls == ["b.pdf", "b.png"]
    assert "FILE FAILED" in (tmp_path / "out" / "a_logs.txt").read_text()
