"""The right one of several readings: what is sure, and what most papers say.

A value read unsurely, or on one paper only, gives way to one that was read clearly
or stands on more papers. Only words that were read are written.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

from torus.config.schemas import TemplateConfig
from torus.core.models import TranscribedText
from torus.core.types import FieldType
from torus.mapping.answers import edit_distance
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.service.address_papers import not_the_customers
from torus.validate.format import date_parts
from torus.validate.lookup import (
    big_cities,
    normalise_place,
    state_of_district,
    std_codes,
)

if TYPE_CHECKING:
    from torus.service.one_home import Home

_Place = tuple[int, TranscribedText]

_SURE = 0.95
_CLEAR = 0.8
_UNSURE = 0.7
_GUESS = 0.5
_LIKE = 0.8
_LONG = 6
_PAPERS = 3
_MISREAD = 3
_MOST_RATE = 40.0
_MONEY = re.compile(
    r"\b(?:amount|amt|total|value|rs|rupees|balance|limit|income|assets?)\b", re.I
)
_TITLE = re.compile(
    r"^\W*(?:(?:mr|mrs|ms|m/s|shri|sri|smt|selvi|kum|messrs)\b[\s./]*)+", re.I
)
_AFTER_NAME = re.compile(r"\s*(?:[,(…]|\.{2,}|\b[swdc]\s?/\s?o\b).*$", re.I | re.S)
_DISTRICT = re.compile(r"\W*(?:dist|district|dt)\b\W*([a-z]{5,})\W*", re.I)
_BORROWER = re.compile(r"\bborrower\b", re.I)
_SAVINGS = re.compile(r"\b(?:sb|savings?)\b.*\bno\b", re.I)
_ACCOUNT = re.compile(r"\b(?:sb|savings?|account|a/?c)\b", re.I)
_MOBILE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")
_BIRTH = re.compile(r"birth|\bd\W?o\W?b\b", re.I)
_SELF = re.compile(r"^self\s+(?!employ)(?=\w+\s+\w+)", re.I)


def without_money(
    stem: str, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A sum in rupees is no address and no PIN code; the loan number no account."""
    parts = template.address_parts
    own = re.sub(r"\D", "", stem)

    def wrong(item: FieldObservation) -> bool:
        spec = template.field(item.column_key)
        digits = re.sub(r"\D", "", item.text)
        if spec is not None and spec.type is FieldType.ACCOUNT:
            return (
                len(own) >= _LONG + 2
                and digits != own
                and edit_distance(digits, own) == 1
                and not _ACCOUNT.search(item.pdf_label or "")
            )
        if parts is None:
            return False
        if item.column_key in {*parts.lines, parts.city, parts.pin} and (
            not_the_customers(item.pdf_label or "", item.section_id, item.text)
        ):
            return True
        if item.column_key not in {*parts.lines, parts.pin}:
            return False
        bare = not re.search(r"[^\W\d_]", item.text)
        return bare and _MONEY.search(item.pdf_label or "") is not None

    return [i for i in observations if not wrong(i)]


def choose(home: Home) -> None:
    for step in (
        _names,
        _work,
        _clear_district,
        _district_of_line,
        _second_district,
        _fuller_town,
        _town_not_colony,
        _village_of_door,
        _town_as_third_line,
        _area_to_third_line,
        _rate,
        _dates,
        _sanction_letter,
        _code_of_town,
        _mobiles,
        _identity,
        _account,
    ):
        step(home)


def _texts(home: Home) -> Iterator[_Place]:
    for index, texts in home.pages:
        for text in texts:
            yield index, text


def _conf(text: TranscribedText) -> float:
    return text.model_confidence or 0.0


def _read_as(home: Home, key: str) -> float:
    """How surely the value of this cell was read on its own page."""
    value, page = compact_text(home.value(key)), home.page(key)
    return max(
        (
            _conf(t)
            for i, t in _texts(home)
            if i == page and value and value in compact_text(t.value)
        ),
        default=0.0,
    )


def _name_in(text: str) -> str:
    return _AFTER_NAME.sub("", _TITLE.sub("", text)).strip(" .,-'")


def _names(home: Home) -> None:
    """The spelling that is sure on more papers than the one that was taken."""
    keys = [k for k in home.template.same_person_names if k in home.row]
    told: dict[str, dict[int, tuple[float, str, TranscribedText]]] = defaultdict(dict)
    for index, text in _texts(home):
        asked = text.asked_field in home.template.same_person_names
        if not asked and not _BORROWER.search(text.label):
            continue
        name = _name_in(text.value)
        if not re.fullmatch(r"[A-Za-z .\-]{5,40}", name):
            continue
        now = told[compact_text(name)].get(index)
        if now is None or _conf(text) > now[0]:
            told[compact_text(name)][index] = (_conf(text), name, text)

    def weight(name: str) -> float:
        return sum(c for c, _, _ in told.get(name, {}).values())

    for key in keys:
        value = compact_text(_name_in(home.value(key)))
        if not value:
            _named_as_borrower(home, key)
            continue
        better = [
            name
            for name, pages in told.items()
            if name != value
            and name[0] == value[0]
            and home.alike(name, value) >= _LIKE
            and abs(len(name) - len(value)) <= 1
            and name not in value
            and len(pages) > 1
            and max(c for c, _, _ in pages.values()) >= _SURE - 0.02
            and weight(name) >= weight(value) + 0.3
        ]
        if not better:
            continue
        better.sort(key=weight, reverse=True)
        index, (_, name, text) = max(
            told[better[0]].items(), key=lambda found: found[1][0]
        )
        home.put(key, name, (index, text))


def _named_as_borrower(home: Home, key: str) -> None:
    """No name was found, and two papers call the same person the borrower."""
    found: list[tuple[float, str, int, TranscribedText]] = []
    for index, text in _texts(home):
        if text.asked_field in home.template.same_person_names and _BORROWER.search(
            f"{text.section} {text.label} {text.value}"
        ):
            name = _name_in(text.value)
            if re.fullmatch(r"[A-Za-z .\-]{7,40}", name) and " " in name:
                found.append((_conf(text), name, index, text))
    for conf, name, index, text in sorted(found, key=lambda f: -f[0]):
        if conf >= _SURE and any(
            other != index and home.alike(compact_text(name), compact_text(n)) >= 0.9
            for _, n, other, _ in found
        ):
            home.put(key, name, (index, text))
            return


def _work(home: Home) -> None:
    """ "self Ready Made Garment"; and work that another paper spells surely."""
    for spec in home.template.fields:
        key = spec.key
        if not spec.prefer_fuller or not home.value(key):
            continue
        value = home.value(key)
        if _SELF.search(value):
            home.put(key, _SELF.sub("", value), home.row[key])
        if _read_as(home, key) >= _CLEAR:
            continue
        sure = {
            compact_text(t.value): (i, t)
            for i, t in _texts(home)
            if _conf(t) >= _SURE
            and re.fullmatch(r"[A-Za-z .&]+", t.value.strip())
            and len(t.value.split()) == len(value.split()) > 1
            and home.alike(compact_text(t.value), compact_text(value)) >= _LIKE
        }
        sure.pop(compact_text(value), None)
        if len(sure) == 1:
            place = next(iter(sure.values()))
            home.put(key, place[1].value, place)


def _known_town(name: str) -> bool:
    return normalise_place(name) in big_cities() or state_of_district(name) is not None


def _district_of_line(home: Home) -> None:
    """An unsure town, where the address itself ends in "Dist- Town"."""
    key = home.parts.city
    if home.value(key) and (_known_town(home.value(key)) or _read_as(home, key) >= 0.9):
        return
    for line in reversed(home.parts.lines):
        said = _DISTRICT.fullmatch(home.value(line))
        page = home.page(line)
        if said and page is not None and _read_as(home, line) >= _SURE:
            home.keep(key, said[1], page + 1)
            return


def _clear_district(home: Home) -> None:
    """An unsure "Dist- Town", which two other papers show clearly."""
    lines = [k for k in home.parts.lines if _DISTRICT.fullmatch(home.value(k))]
    if len(lines) != 1 or _read_as(home, lines[0]) >= _CLEAR:
        return
    unsure = _DISTRICT.fullmatch(home.value(lines[0]))
    told: dict[str, dict[int, TranscribedText]] = defaultdict(dict)
    for index, text in _texts(home):
        bare = re.sub(r"\([^)]*\)", "", text.value)
        said = _DISTRICT.fullmatch(bare) or _DISTRICT.fullmatch(f"{text.label} {bare}")
        if said and _conf(text) >= _SURE:
            told[said[1].lower()].setdefault(index, text)
    if unsure is None or len(told) != 1:
        return
    name, pages = next(iter(told.items()))
    if len(pages) < 2 or home.alike(name, unsure[1].lower()) < _UNSURE:
        return
    index, text = next(iter(pages.items()))
    last = home.parts.lines[-1]
    if lines[0] != last and not home.value(last):
        home.clear(lines[0])
        home.put(last, text.value, (index, text))
    else:
        home.put(lines[0], text.value, (index, text))


def _second_district(home: Home) -> None:
    """Two readings of "Dist- Town" in two lines: the surer one stays."""
    lines = [k for k in home.parts.lines if _DISTRICT.fullmatch(home.value(k))]
    if len(lines) > 1:
        surest = max(lines, key=lambda k: _read_as(home, k))
        for key in lines:
            if key != surest:
                home.clear(key)


def _fuller_town(home: Home) -> None:
    """ "Lake" as the town, where two other papers say "Laketown"."""
    key = home.parts.city
    town = compact_text(home.value(key))
    if len(town) < 4 or _known_town(home.value(key)):
        return
    told: dict[str, dict[int, str]] = defaultdict(dict)
    for index, text in _texts(home):
        name = text.value.strip(" .,-")
        place = compact_text(text.label) == "place" or text.asked_field == key
        if (
            place
            and re.fullmatch(r"[A-Za-z]+", name)
            and _conf(text) >= _CLEAR
            and len(name) >= len(town) + 3
            and name.lower().startswith(town)
        ):
            told[name.lower()][index] = name
    if len(told) == 1:
        pages = next(iter(told.values()))
        if len(pages) > 1:
            index, name = next(iter(pages.items()))
            home.keep(key, name, index + 1)


def _town_not_colony(home: Home) -> None:
    """ "LAKETOWN COLONY" as the town, which another paper names without colony."""
    key = home.parts.city
    town = re.sub(r"\W+(?:colony|street|nagar)\W*$", "", home.value(key), flags=re.I)
    if town == home.value(key) or len(compact_text(town)) < _LONG:
        return
    for index, text in _texts(home):
        bare = re.sub(r"\([^)]*\)", "", text.value).strip()
        if _conf(text) >= _SURE and compact_text(bare) == compact_text(town):
            home.keep(key, bare, index + 1)
            return


def _village_of_door(home: Home) -> None:
    """ "2/133, LAKEVILLAGE POST-625001": the village beside this door number."""
    one, last = home.parts.lines[0], home.parts.lines[-1]
    door, pin = home.door(one), home.value(home.parts.pin)
    if door is None or not pin or home.value(last):
        return
    found: dict[str, _Place] = {}
    for index, text in _texts(home):
        said = re.fullmatch(
            r"\W*([\d/\-]+)\W+([A-Za-z]{6,})\W*(?:post|p\.?o)\W*(\d{6})\W*",
            text.value,
            re.I,
        )
        if said and said[1] == door and said[3] == pin and _conf(text) >= _SURE:
            found.setdefault(said[2].upper(), (index, text))
    if len(found) == 1:
        name, place = next(iter(found.items()))
        if not any(name.lower() in home.value(k).lower() for k in home.parts.lines):
            home.put(last, name, place)


def _town_as_third_line(home: Home) -> None:
    """The misread town as third line, where another paper has the area."""
    last, town = home.parts.lines[-1], home.value(home.parts.city)
    value = home.value(last)
    if (
        not value
        or "," in value
        or home.is_mark(last)
        or _DISTRICT.fullmatch(value)
        or _read_as(home, last) >= _UNSURE
        or home.alike(compact_text(value), compact_text(town)) < 0.6
    ):
        return
    said = [
        (i, t)
        for i, t in _texts(home)
        if (t.asked_field == last or compact_text(t.section) == "address")
        and i != home.page(last)
        and _conf(t) >= 0.65
        and re.fullmatch(r"[A-Za-z]{5,}\W*", t.value.strip())
        and home.alike(compact_text(t.value), compact_text(town)) < 0.6
    ]
    if len({compact_text(t.value) for _, t in said}) == 1:
        home.put(last, said[0][1].value, said[0])


def _area_to_third_line(home: Home) -> None:
    """The area at the end of line 2 stands on a line of its own on the form."""
    line, last = home.parts.lines[1], home.parts.lines[-1]
    words = home.value(line).split()
    third = home.value(last)
    if len(words) < 5 or "," in home.value(line) or not home.is_mark(last):
        return
    tail = " ".join(words[-2:])
    for _, text in _texts(home):
        if (
            text.asked_field == last
            and _conf(text) >= _GUESS
            and len(text.value.split()) == 2
            and compact_text(text.value.split()[1]) == compact_text(words[-1])
            and home.alike(compact_text(text.value), compact_text(tail)) >= _UNSURE
        ):
            home.put(last, f"{tail}, {third}", home.row[last])
            home.put(line, " ".join(words[:-2]), home.row[line])
            return


def _rate(home: Home) -> None:
    """A rate that was hardly readable, and one that another paper shows clearly."""
    for spec in home.template.fields:
        if "interest_rate" not in spec.validators or not home.value(spec.key):
            continue
        if _read_as(home, spec.key) >= _GUESS:
            continue
        clear: dict[float, _Place] = {}
        for index, text in _texts(home):
            said = re.fullmatch(r"\W*(\d{1,2}\.\d{1,2})\s*(%?)\W*", text.value)
            if (
                said
                and text.asked_field == spec.key
                and _conf(text) >= _SURE
                and 2 < float(said[1]) < _MOST_RATE
            ):
                clear.setdefault(float(said[1]), (index, text))
        if len(clear) == 1:
            place = next(iter(clear.values()))
            home.put(spec.key, place[1].value, place)


def _written(text: TranscribedText) -> str:
    parts = re.split(r"[\s.\-/]+", text.value.strip(" .,"))
    return "/".join(p.zfill(2) for p in parts)


def _full_year(texts: Iterable[TranscribedText]) -> TranscribedText | None:
    return next((t for t in texts if re.search(r"(?:19|20)\d\d", t.value)), None)


def _dates(home: Home) -> None:
    """The birth date of most papers, with the year in four digits if it was so read."""
    for spec in home.template.fields:
        now = date_parts(home.value(spec.key)) if spec.youngest else None
        if now is None:
            continue
        said: dict[tuple[int, int, int], dict[int, TranscribedText]] = defaultdict(dict)
        for index, text in _texts(home):
            day = date_parts(text.value.strip(" ."))
            if (
                day
                and text.asked_field == spec.key
                and _conf(text) >= _SURE
                and _BIRTH.search(f"{text.section} {text.label}")
            ):
                kept = said[day].get(index)
                if kept is None or len(text.value) > len(kept.value):
                    said[day][index] = text
        most = max(said, key=lambda d: len(said[d]), default=now)
        seen = len(said.get(now, {}))
        if len(said[most]) < _PAPERS or len(said[most]) < seen + 2:
            most = now
        full = _full_year(said[most].values()) if most in said else None
        if full is None or (
            most == now and re.search(r"(?:19|20)\d\d", home.value(spec.key))
        ):
            continue
        index = next(i for i, t in said[most].items() if t is full)
        home.put(spec.key, _written(full), (index, full))


def _sanction_letter(home: Home) -> None:
    """No sanction date was found: the one day that stands on most of the papers.

    Otherwise the day of the only sanction letter, when another paper has it too.
    """
    key = "sanction_date"
    if key not in home.row or date_parts(home.value(key)):
        return
    letters: set[tuple[int, int, int]] = set()
    papers: dict[tuple[int, int, int], dict[int, TranscribedText]] = defaultdict(dict)
    for index, text in _texts(home):
        day = date_parts(text.value.strip(" ."))
        label = compact_text(text.label or text.section)
        if day is None or _conf(text) < _SURE or label not in ("date", "dated"):
            continue
        papers[day].setdefault(index, text)
        if home.kinds.get(index) == "sanction_letter":
            letters.add(day)
    count = {d: len(pages) for d, pages in papers.items()}
    most = [d for d in count if count[d] == max(count.values())]
    if len(most) == 1 and count[most[0]] >= _PAPERS:
        day = most[0]
    elif len(letters) == 1 and count[next(iter(letters))] > 1:
        day = letters.pop()
    else:
        return
    text = _full_year(papers[day].values()) or next(iter(papers[day].values()))
    index = next(i for i, t in papers[day].items() if t is text)
    home.put(key, _written(text), (index, text))


def _code_of_town(home: Home) -> None:
    """The dialling code is that of the town, when a phone box shows it."""
    code, line = "std_code", "landline_no"
    if code not in home.row or line not in home.row:
        return
    town = std_codes().get(normalise_place(home.value(home.parts.city)))
    if town is None:
        return
    right = "0" + town.lstrip("0")
    number = re.sub(r"\D", "", home.value(line))
    if number.startswith(right) and len(number) == 11:
        home.put(line, number[len(right) :], home.row[line])
        home.put(code, right, home.row[line])
        return
    if not home.value(code) or home.value(code) == right:
        return
    for index, text in _texts(home):
        if text.asked_field == line and re.match(rf"\D*{right}\D+\d", text.value):
            home.put(code, right, (index, text))
            return


def _mobiles(home: Home) -> None:
    """Two mobiles in one box; and the office mobile, when no second was found."""
    first, second = "mobile_no", "mobile_no_1"
    now = re.sub(r"\D", "", home.value(first))[-10:]
    if second not in home.row or len(now) != 10:
        return
    for index, text in _texts(home):
        both = _MOBILE.findall(text.value)
        if len(both) == 2 and now in both and _conf(text) >= _SURE:
            other = next((n for n in both if n != now), None)
            if other:
                home.put(second, other, (index, text))
            return
    if home.value(second):
        return
    office = {
        text.value.strip(): (index, text)
        for index, text in _texts(home)
        if home.kinds.get(index) == "application_form"
        and compact_text(text.section) == "office"
        and compact_text(text.label) == "mobile"
        and _conf(text) >= _SURE
        and _MOBILE.fullmatch(text.value.strip())
    }
    if len(office) == 1 and now not in office:
        number, place = next(iter(office.items()))
        if edit_distance(number, now) > _MISREAD:
            home.put(second, number, place)


def _on_most(home: Home, key: str, shape: Callable[[str], str | None]) -> None:
    now = shape(home.value(key))
    said: dict[str, dict[int, TranscribedText]] = defaultdict(dict)
    for index, text in _texts(home):
        number = shape(text.value)
        if number and _conf(text) >= _SURE:
            said[number].setdefault(index, text)
    most = max(said, key=lambda n: len(said[n]), default=None)
    if most is None or now is None or most == now:
        return
    if len(said[most]) >= _PAPERS and len(said[most]) > len(said.get(now, {})) + 1:
        index, text = next(iter(said[most].items()))
        home.put(key, text.value, (index, text))


def _identity(home: Home) -> None:
    """The Aadhaar number on most papers, not that of a parent on one."""

    def twelve(text: str) -> str | None:
        digits = re.sub(r"\s", "", text)
        return digits if re.fullmatch(r"[2-9]\d{11}", digits) else None

    _on_most(home, "aadhaar_no", twelve)


def _account(home: Home) -> None:
    """ "SB No 18882" on a paper beats a number whose label names no account."""
    for spec in home.template.fields:
        if spec.type is not FieldType.ACCOUNT or not home.value(spec.key):
            continue
        cell = home.row[spec.key]
        if any(_ACCOUNT.search(f"{e.pdf_label} {e.section_id}") for e in cell.evidence):
            continue
        said: dict[str, dict[int, TranscribedText]] = defaultdict(dict)
        named: set[str] = set()
        for index, text in _texts(home):
            number = text.value.strip()
            if re.fullmatch(r"\d{4,18}", number) and _conf(text) >= _SURE:
                said[number].setdefault(index, text)
                if _SAVINGS.search(text.label):
                    named.add(number)
        named = {n for n in named if len(said[n]) > 1}
        if len(named) == 1:
            number = named.pop()
            if number != home.value(spec.key):
                index, text = next(iter(said[number].items()))
                home.put(spec.key, number, (index, text))
