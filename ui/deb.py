"""The client's checked values (the DEB file), set beside what Torus extracted."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import openpyxl
import yaml

# The checked workbook, looked for in the folder beside the repo.
DEB_PATTERN = "Torus Documentation/DEB*.xlsx"
HEADER_ROWS = 5  # the headers may stand below a line of notes
# How much a shared value says that two records are the same customer.
CLUES = {
    "customer_name": 3,
    "person_name": 3,
    "page_count": 2,
    "address_pincode": 1,
    "dob": 4,
    "mobile_no": 5,
    "mobile_no_1": 5,
    "mobile_no_2": 5,
    "landline_no": 4,
    "email_id": 5,
    "dl_no": 6,
    "pan": 6,
    "passport": 6,
    "voter_id": 6,
}
NAMES = ("customer_name", "person_name")
# A name alone is shared by many people: ask for more, and a clear lead over the next.
ENOUGH = 8
LEAD = 3
_load_lock = threading.Lock()

Record = list[str]


@dataclass(frozen=True)
class Account:
    number: str
    rows: tuple[tuple[int, tuple[str, ...]], ...]  # Excel row, values


@lru_cache(maxsize=4)
def template_columns(template: Path) -> dict[str, int]:
    """Column key -> position from 0."""
    data = yaml.safe_load(template.read_text(encoding="utf-8"))
    return {field["key"]: field["excel_col"] - 1 for field in data["fields"]}


def shown(value: Any, number_format: str) -> str:
    """A cell as a person sees it in Excel."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return f"{value:%d/%m/%Y}"
    if isinstance(value, float | int) and not isinstance(value, bool):
        if "%" in number_format:
            return f"{round(value * 100, 4):g}%"
        return str(int(value)) if float(value).is_integer() else str(value)
    return str(value).strip()


def _plain(text: str) -> str:
    return re.sub(r"[\W_]", "", text).casefold()


def _date(text: str) -> tuple[int, int, int] | None:
    parts = re.findall(r"\d+", text)
    if len(parts) != 3:
        digits = "".join(parts)
        if len(digits) != 8 or re.search(r"[^\d\s./-]", text):
            return None
        parts = [digits[:2], digits[2:4], digits[4:]]
    day, month, year = (int(part) for part in parts)
    if len(parts[2]) == 2:
        year += 1900 if year > 30 else 2000
    return (day, month, year)


def same(ours: str, theirs: str, key: str | None = None) -> bool:
    """Equal apart from capitals, spaces, punctuation and how it is written."""
    if _plain(ours) == _plain(theirs) and "%" not in ours + theirs:
        return True
    if key in {"dob", "sanction_date"}:
        first = _date(ours)
        return first is not None and first == _date(theirs)
    if key == "roi":
        numbers = [
            re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%?.*", t) for t in (ours, theirs)
        ]
        if numbers[0] and numbers[1]:
            return float(numbers[0][1]) == float(numbers[1][1])
    # DEB writes a single home as H, Torus as H or H1.
    return key == "address_type" and _type(ours) == _type(theirs)


def _type(text: str) -> str:
    plain = _plain(text)
    return f"{plain}1" if len(plain) == 1 else plain


def load(path: Path, headers: list[str]) -> tuple[Account, ...]:
    with _load_lock:  # two pages opened together must not both read the file
        return _load(path, path.stat().st_mtime_ns, tuple(headers))


@lru_cache(maxsize=2)
def _load(path: Path, _changed: int, headers: tuple[str, ...]) -> tuple[Account, ...]:
    """The accounts of the sheet that has exactly the template's columns."""
    accounts: dict[str, list[tuple[int, tuple[str, ...]]]] = {}
    with path.open("rb") as handle:
        book = openpyxl.load_workbook(handle, read_only=True, data_only=True)
        for sheet in book.worksheets:
            found = False
            for number, cells in enumerate(sheet.iter_rows(), start=1):
                values = tuple(
                    shown(cell.value, cell.number_format or "") for cell in cells
                )[: len(headers)]
                if found:
                    if values and values[0]:
                        accounts.setdefault(values[0], []).append((number, values))
                elif values == headers:
                    found = True
                elif number >= HEADER_ROWS:
                    break
            if found:
                break
        book.close()
    return tuple(Account(number, tuple(rows)) for number, rows in accounts.items())


def find_account(
    accounts: tuple[Account, ...],
    name: str,
    pages: int,
    records: list[Record],
    columns: dict[str, int],
) -> tuple[Account, list[str]] | None:
    """The customer's account and what it was recognised by, or None."""
    for account in accounts:
        numbers = {account.number}
        numbers |= {row[columns["existing_lan_no"]] for _, row in account.rows}
        if name in numbers:
            return account, ["file name"]
    scored = []
    for account in accounts:
        clues = []
        for key in CLUES:
            column = columns[key]
            if key == "page_count":
                ours = {str(pages)}
            else:
                ours = {_plain(record[column]) for record in records} - {"", "notfound"}
            theirs = {_plain(row[column]) for _, row in account.rows}
            if ours & theirs:
                clues.append(key)
        if any(key in clues for key in NAMES):
            scored.append((sum(CLUES[key] for key in clues), account, clues))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < ENOUGH:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < LEAD:
        return None
    return scored[0][1], [key.replace("_", " ") for key in scored[0][2]]


def pair_rows(
    records: list[Record], account: Account, columns: dict[str, int]
) -> list[tuple[int | None, int | None]]:
    """Which of our rows stands for which DEB row; None where one side has none."""
    kind = columns["address_type"]
    options = []
    for i, ours in enumerate(records):
        for j, (_, theirs) in enumerate(account.rows):
            a, b = _type(ours[kind]), _type(theirs[kind])
            if a and b and a[0] != b[0]:
                continue  # a home is never an office
            score = 4 * (a == b)
            score += 2 * same(
                ours[columns["person_name"]], theirs[columns["person_name"]]
            )
            for key in ("address_pincode", "address_line1"):
                value = ours[columns[key]]
                score += 2 * bool(value and same(value, theirs[columns[key]]))
            options.append((-score, abs(i - j), i, j))
    pairs: dict[int, int] = {}
    for _, _, i, j in sorted(options):
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    joined: list[tuple[int | None, int | None]] = [
        (i, pairs.get(i)) for i in range(len(records))
    ]
    used = set(pairs.values())
    return joined + [(None, j) for j in range(len(account.rows)) if j not in used]


def compare(
    path: Path,
    template: Path,
    name: str,
    pages: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """DEB values for every row, each marked same, different, missing or unmarked."""
    headers = [field["name"] for field in rows[0]["fields"]] if rows else []
    records = [[field["value"] for field in row["fields"]] for row in rows]
    columns = template_columns(template)
    if len(headers) != len(columns):
        return {"found": False}
    match = find_account(load(path, headers), name, pages, records, columns)
    if match is None:
        return {"found": False}
    account, clues = match
    keys = {position: key for key, position in columns.items()}
    result = []
    for i, j in pair_rows(records, account, columns):
        if j is None:
            result.append({"row": i, "deb_row": None, "values": [], "marks": []})
            continue
        number, theirs = account.rows[j]
        marks = []
        for position, value in enumerate(theirs):
            status = rows[i or 0]["fields"][position]["status"]
            if i is None and status != "client":
                status = ""  # the whole row is missing, so its values are too
            ours = records[i][position] if i is not None else ""
            if not value or (not ours and status in {"client", "first_row"}):
                marks.append("")  # nothing to compare, or not for Torus to fill
            elif not ours:
                marks.append("missing")
            else:
                equal = same(ours, value, keys.get(position))
                marks.append("same" if equal else "different")
        result.append({"row": i, "deb_row": number, "values": theirs, "marks": marks})
    return {
        "found": True,
        "account": account.number,
        "matched_by": clues,
        "type_column": columns["address_type"],
        "rows": result,
    }
