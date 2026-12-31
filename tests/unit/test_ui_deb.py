"""Checked (DEB) values beside the extracted ones."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
import pytest
import yaml
from ui.deb import compare, same, shown

KEYS = [
    "bank_lan",
    "existing_lan_no",
    "customer_name",
    "person_name",
    "address_type",
    "address_line1",
    "address_pincode",
    "dob",
    "mobile_no",
    "mobile_no_1",
    "mobile_no_2",
    "landline_no",
    "email_id",
    "dl_no",
    "pan",
    "passport",
    "voter_id",
    "page_count",
    "id",
]


def _record(**values: Any) -> list[Any]:
    return [values.get(key) for key in KEYS]


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    template = tmp_path / "t.yaml"
    fields = [{"key": key, "excel_col": n} for n, key in enumerate(KEYS, 1)]
    template.write_text(yaml.safe_dump({"fields": fields}), encoding="utf-8")
    book = openpyxl.Workbook()
    book.active.append(["a note above the headers"])
    book.active.append(KEYS)
    person = {"customer_name": "Test Person", "person_name": "Test Person"}
    one = {**person, "bank_lan": "111122223333", "page_count": 9.0, "id": 77.0}
    for kind, pin in (("H", 560001.0), ("H2", 570002.0), ("W", 560003.0)):
        book.active.append(_record(**one, address_type=kind, address_pincode=pin))
    # The same name and another customer.
    two = {**person, "bank_lan": "444455556666", "page_count": 20.0}
    book.active.append(_record(**two, address_type="H", address_pincode=600001.0))
    deb = tmp_path / "deb.xlsx"
    book.save(deb)
    return deb, template


def _rows(*records: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "fields": [
                {
                    "name": key,
                    "value": record.get(key, ""),
                    "status": "client" if key == "id" else "check",
                }
                for key in KEYS
            ]
        }
        for record in records
    ]


PERSON = {"customer_name": "TEST PERSON", "person_name": "TEST PERSON"}


def test_rows_are_paired_by_address_and_the_missing_one_is_added(
    files: tuple[Path, Path],
) -> None:
    rows = _rows(
        {**PERSON, "address_type": "W", "address_pincode": "560 003"},
        {**PERSON, "address_type": "H1", "address_pincode": "560009"},
    )
    result = compare(*files, "SCAN1", 9, rows)
    assert result["account"] == "111122223333"
    assert [(r["row"], r["deb_row"]) for r in result["rows"]] == [
        (0, 5),
        (1, 3),
        (None, 4),
    ]
    pin, identity = KEYS.index("address_pincode"), KEYS.index("id")
    assert [r["marks"][pin] for r in result["rows"]] == ["same", "different", "missing"]
    # Columns the client fills are not Torus mistakes.
    assert [r["marks"][identity] for r in result["rows"]] == ["", "", ""]
    assert result["rows"][0]["values"][identity] == "77"


def test_the_file_name_is_enough(files: tuple[Path, Path]) -> None:
    result = compare(*files, "444455556666", 1, _rows({}))
    assert (result["account"], result["matched_by"]) == ("444455556666", ["file name"])


def test_a_name_alone_or_a_tie_is_not_a_match(files: tuple[Path, Path]) -> None:
    # Only one account has this name, and still nothing else agrees.
    book = openpyxl.load_workbook(files[0])
    book.active.delete_rows(6)
    book.save(files[0])
    assert not compare(*files, "SCAN1", 5, _rows(PERSON))["found"]


def test_two_customers_with_one_name_are_told_apart(files: tuple[Path, Path]) -> None:
    assert not compare(*files, "SCAN1", 5, _rows(PERSON))["found"]
    assert not compare(*files, "SCAN1", 9, _rows({"address_pincode": "560001"}))[
        "found"
    ]


@pytest.mark.parametrize(
    ("ours", "theirs", "key", "equal"),
    [
        ("9TH CROSS, A-B", "9thcrossab", None, True),
        ("0 6 0 7 1 9 7 3", "06/07/1973", "dob", True),
        ("6.7.73", "06/07/1973", "dob", True),
        ("07/06/1973", "06/07/1973", "dob", False),
        ("12.20 % p.a.", "12.2%", "roi", True),
        ("41%", "4.1%", "roi", False),
        ("H1", "H", "address_type", True),
        ("H2", "H", "address_type", False),
    ],
)
def test_same_value_written_differently(
    ours: str, theirs: str, key: str | None, equal: bool
) -> None:
    assert same(ours, theirs, key) is equal


def test_cells_are_shown_as_in_excel() -> None:
    assert shown(0.041, "0.00%") == "4.1%"
    assert shown(560001.0, "General") == "560001"
    assert shown(datetime(1973, 7, 6), "mm-dd-yy") == "06/07/1973"
    assert shown(None, "General") == ""
