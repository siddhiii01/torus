"""Pictures of the sent pieces and marked values (synthetic pages and text)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PIL import Image

from torus.config.schemas import FieldSpec, VisionLocalizationConfig
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    FieldLocalization,
    FieldLocalizationBatch,
)
from torus.core.types import FieldType
from torus.output.page_images import (
    EXACT,
    LABEL,
    NOWHERE,
    PageImages,
    find_text,
    locate_value,
)
from torus.readers.general_vlm.local_vlm import LocalVlmReader

WHOLE = BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def _word(text: str, x0: float, y0: float) -> tuple[str, BBox]:
    return text, BBox(x0=x0, y0=y0, x1=x0 + 0.1, y1=y0 + 0.05)


WORDS = [
    _word("Mobile", 0.1, 0.1),
    _word("Number", 0.2, 0.1),
    _word("98765", 0.4, 0.1),
    _word("43210", 0.5, 0.1),
    _word("City", 0.1, 0.6),
]


def _item(label: str, value: str, piece: BBox = WHOLE) -> FieldLocalization:
    return FieldLocalization(
        field_key="f",
        field_label=label,
        section_id="s",
        page_index=0,
        label_bbox=piece,
        value_bbox=piece,
        value=value,
        method=TRANSCRIPTION_METHOD,
    )


def test_value_then_label_then_piece() -> None:
    how, box = locate_value(_item("Mobile Number", "9876543210"), WORDS)
    assert how == EXACT and (box.x0, round(box.x1, 2)) == (0.4, 0.6)
    how, box = locate_value(_item("Mobile Number", "9000000001"), WORDS)
    assert how == LABEL and box.x0 == 0.1
    assert locate_value(_item("Pet", "CAT"), WORDS) == (NOWHERE, WHOLE)


def test_repeated_label_is_told_apart_by_its_section_or_not_at_all() -> None:
    form = [
        _word("Residence", 0.1, 0.1),
        _word("Street", 0.1, 0.2),
        _word("Office", 0.1, 0.5),
        _word("Street", 0.1, 0.6),
    ]

    def box(section: str) -> tuple[str, BBox]:
        item = _item("Street", "MILL LANE").model_copy(update={"section_id": section})
        return locate_value(item, form)

    assert box("office")[1].y0 == 0.6
    assert box("residence")[1].y0 == 0.2
    assert box("unknown") == (NOWHERE, WHOLE)


def test_only_the_values_own_piece_is_searched() -> None:
    lower = BBox(x0=0.0, y0=0.5, x1=1.0, y1=1.0)
    assert locate_value(_item("Mobile Number", "9876543210", lower), WORDS) == (
        NOWHERE,
        lower,
    )
    assert find_text("M", WORDS) == []  # too short to point at anything


def test_saved_piece_is_the_image_the_model_got(tmp_path: Path) -> None:
    sent: list[Image.Image] = []

    class Client:
        def complete_structured(self, *args: Any, **kwargs: Any) -> object:
            sent.append(kwargs["image"])
            return SimpleNamespace(text=json.dumps({"items": []}), done_reason="stop")

    images = PageImages(tmp_path / "scan", names={})
    page = Image.new("RGB", (300, 400), "white")
    images.page(0, "application_form", page)
    spec = FieldSpec(
        key="city", excel_header="City", description="d", type=FieldType.TEXT
    )
    LocalVlmReader(client=cast(Any, Client())).transcribe_page_fields(
        page,
        [spec],
        VisionLocalizationConfig(mode="transcribe", tile_rows=2, tile_cols=1),
        page_index=0,
        on_image=lambda *args: images.sent(0, *args),
    )
    folder = tmp_path / "scan" / "page_01_application_form"
    files = sorted(p.name for p in folder.iterdir())
    assert files == [
        "1_cleaned_page.jpg",
        "2_sent_piece_1_of_2.jpg",
        "2_sent_piece_2_of_2.jpg",
    ]
    with Image.open(folder / files[1]) as saved:
        assert saved.size == sent[0].size


def test_marks_are_drawn_and_a_new_run_replaces_only_its_own_pictures(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "scan"
    images = PageImages(folder, names={"f": "City"}, find_words=lambda _: WORDS)
    page = Image.new("RGB", (300, 400), "white")
    images.page(0, None, page)
    images.values(0, page, FieldLocalizationBatch(fields=[_item("City", "PUNE")]))
    made = folder / "page_01_unknown_type"
    assert (made / "3_values_marked.jpg").exists()
    (made / "my_note.txt").write_text("keep")
    PageImages(folder, names={})
    assert [p.name for p in made.iterdir()] == ["my_note.txt"]


def test_a_broken_word_finder_does_not_stop_the_run(tmp_path: Path) -> None:
    def broken(_: Image.Image) -> list[tuple[str, BBox]]:
        raise RuntimeError("no engine")

    images = PageImages(tmp_path, names={}, find_words=broken)
    page = Image.new("RGB", (30, 40), "white")
    images.page(0, "other", page)
    images.values(0, page, FieldLocalizationBatch(fields=[_item("City", "PUNE")]))
    assert (tmp_path / "page_01_other" / "3_values_marked.jpg").exists()


@pytest.mark.parametrize("flag", [True, False])
def test_images_are_saved_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: bool
) -> None:
    from torus import cli

    (tmp_path / "scan.pdf").write_bytes(b"x")
    seen: list[object] = []

    def fake(args: object, **kwargs: object) -> int:
        seen.append(kwargs["images_path"])
        return 0

    monkeypatch.setattr(cli, "_run_pipeline", fake)
    out = tmp_path / "output"
    argv = ["run", str(tmp_path / "scan.pdf"), "--template", "deb_v1"]
    cli.main([*argv, "--out", str(out), *(["--save-images"] if flag else [])])
    assert seen == [out / "images" / "scan" if flag else None]
