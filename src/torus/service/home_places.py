"""Towns, areas and landmarks of the home address, each once and in its own cell.

Used by ``one_home``. A cell takes only words that were read, and only when another
part of the same address (door number, PIN code, town) stands beside them.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from torus.core.models import TranscribedText
from torus.mapping.answers import edit_distance
from torus.readers.general_vlm.transcription import compact_text
from torus.validate.lookup import (
    big_cities,
    district_named,
    known_states,
    normalise_place,
    state_of_district,
    state_of_pin,
)

if TYPE_CHECKING:
    from torus.service.one_home import Home

_SURE = 0.95
_CLEAR = 0.8
_UNSURE = 0.6
_SAME = 0.8
_LONG = 6
_FEW = 3
_GUESS = 0.3
_HALF = 0.5
_PIN = re.compile(r"(?<!\d)([1-9]\d{2})\s?(\d{3})(?!\d)")
_NOT_TOWN = re.compile(r"\b(?:dist|district|dt|pin|code|po|ps)\b\W*", re.IGNORECASE)
_RESIDENCE = re.compile(
    r"\W*(?:self\W*)?(?:owned|rented|own|parental|leased)\W*", re.IGNORECASE
)
_STATE_MARK = re.compile(r"\s+[A-Z]\.[A-Z]\.?$")
_NEAR_MISREAD = re.compile(r"^(?:no|na|n/a)\.?\s+(?=[a-z]{3})", re.IGNORECASE)


def sort_places(home: Home) -> None:
    _no_residence_code(home)
    _house_on_card(home)
    _lines_of_first_page(home)
    _line_is_town(home)
    _said_twice(home)
    _street_twice(home)
    _other_papers(home, home.parts.lines[2], home.parts.pin)
    _surer_third_line(home)
    _own_landmark(home)
    _street_most_say(home)
    _own_pin(home)
    _town(home)
    _other_papers(home, home.parts.city)
    _state(home)


def _plain(text: str) -> str:
    return compact_text(
        re.sub(r"\([^)]*\)|\b(?:dist|dt|tk|vill|po|p\.o)\b\W*", "", text, flags=re.I)
    )


def _no_residence_code(home: Home) -> None:
    """ "Owned" says how somebody lives, not where."""
    for key in home.parts.lines:
        if _RESIDENCE.fullmatch(home.value(key)):
            home.clear(key)


def _house_on_card(home: Home) -> None:
    """The printed house number of a card that names the same village."""
    one, *_, last = home.parts.lines
    if re.search(r"\d", home.value(one)):
        return
    own = [v for k in home.parts.lines if (v := home.value(k))]
    for index, texts in home.pages:
        house = [
            t
            for t in texts
            if compact_text(t.label) in ("houseno", "doorno", "housenumber")
            and (t.model_confidence or 0.0) >= _SURE
            and re.fullmatch(r"[\d/\-]{1,10}[A-Za-z]?", t.value.strip())
        ]
        village = next(
            (
                t
                for t in texts
                if (t.model_confidence or 0.0) >= _SURE
                and len(compact_text(t.value)) >= _LONG
                and any(home.alike(t.value, v) >= _SAME for v in own)
            ),
            None,
        )
        if len({h.value for h in house}) == 1 and village is not None:
            if home.alike(village.value, home.value(one)) >= _SAME:
                home.keep(last, village.value, index + 1)
            home.keep(one, house[0].value, index + 1)
            return


def _lines_of_first_page(home: Home) -> None:
    """Lines that failed the closer look give way to those beside the first one."""
    one, two, three = home.parts.lines[:3]
    page = home.page(one)
    if page is None or home.sure(one) < _SURE or home.page(two) in (None, page):
        return
    if not home.shaky(two) or re.search(r"[A-Za-z]{3}", home.value(two)):
        return
    beside = [
        i
        for i in home.own
        if i.column_key == two
        and i.page_index == page
        and (i.model_confidence or 0.0) >= _SURE
        and re.search(r"[A-Za-z]{3}", i.text)
    ]
    if not beside:
        return
    street, *area = [p.strip() for p in beside[0].text.split(",") if p.strip()]
    home.put_item(two, beside[0], street)
    home.put_item(three, beside[0], ", ".join(area))


def _line_is_town(home: Home) -> None:
    """A first line that only repeats the town: the other papers have the real one."""
    one, two, three = home.parts.lines[:3]
    value = home.value(one)
    if not value or "," in value or re.search(r"\d", value):
        return
    others = [home.value(home.parts.city), home.value(three)]
    if not any(o and home.alike(_plain(value), _plain(o)) >= _SAME for o in others):
        return
    pages = {home.page(three), home.page(two)} - {None}
    found = {
        compact_text(text.value): (index, text)
        for index, texts in home.pages
        if index in pages
        for text in texts
        if text.asked_field == one
        and (text.model_confidence or 0.0) >= _SURE
        and home.alike(text.value, value) < _SAME
        and not re.match(r"\W*[a-z]\s?/\s?o\b", text.value, re.IGNORECASE)
    }
    if len(found) == 1:
        index, text = next(iter(found.values()))
        home.put(one, text.value, (index, text))


def _said_twice(home: Home) -> None:
    """One village read from two papers and written as two lines."""
    lines = home.parts.lines
    for at, key in enumerate(lines):
        for other in lines[at + 1 :]:
            a, b = home.value(key), home.value(other)
            if (
                min(len(_plain(a)), len(_plain(b))) < _LONG
                or re.search(r"\d", a + b)
                or "," in a + b
                or home.page(key) == home.page(other)
            ):
                continue
            x, y = _plain(a), _plain(b)
            if home.alike(x, y) >= 0.75 or y.startswith(x) or x.startswith(y):
                beside = [
                    i
                    for i in home.own
                    if i.column_key == key
                    and i.page_index == home.page(other)
                    and re.search(r"\d", i.text)
                    and (i.model_confidence or 0.0) >= _GUESS
                ]
                if key == lines[0] and len(beside) == 1:
                    home.put_item(key, beside[0], beside[0].text)
                    continue
                if len(y) > len(x) + 2:
                    home.put(key, b, home.row[other])
                home.clear(other)


def _street_twice(home: Home) -> None:
    """ "JADE MILL ROAD LAKESIDE, 18-JADE MILL ROAD" of two boxes that overlap."""
    line, last = home.parts.lines[-2:]
    pieces = [p.strip() for p in home.value(line).split(",") if p.strip()]
    if len(pieces) != 2:
        return
    bare = [re.sub(r"^\W*\d+\W+", "", p) for p in pieces]
    short, long = sorted(bare, key=len)
    count = len(short.split())
    head, tail = " ".join(long.split()[:count]), " ".join(long.split()[count:])
    if count < _FEW or home.alike(head, short) < 0.9:
        return
    home.put(line, short, home.row[line])
    third = home.value(last)
    if tail and compact_text(tail) not in compact_text(third.split(",")[0]):
        home.put(last, ", ".join(filter(None, [tail, third])), home.row[line])
    elif tail and not compact_text(third).startswith(compact_text(tail)):
        home.put(last, f"{tail}, {third}", home.row[last])
    text = home.value(last)
    if home.value(home.parts.state) and _STATE_MARK.search(text):
        home.put(last, _STATE_MARK.sub("", text), home.row[last])


def _other_papers(home: Home, *keys: str) -> None:
    """A third line or PIN code from a paper that shows nothing else of this home."""
    one, two, three = home.parts.lines[:3]
    door = home.door(one)
    names = {
        w
        for key in (one, two)
        for w in re.findall(r"[a-z]{4,}", home.value(key).lower())
        if w not in home.street
    }
    town = compact_text(home.value(home.parts.city))
    if not names or (door is None and home.parts.city not in keys):
        return
    for key in keys:
        page = home.page(key)
        if (
            page is None
            or page in (home.page(one), home.page(two))
            or (home.row[key].reason or "").startswith("TAKEN FROM")
        ):
            continue
        texts = [t for index, ts in home.pages if index == page for t in ts]
        there = " ".join(t.value.lower() for t in texts)
        if (
            any(d == door for i, _, d, _ in home.whole() if i == page)
            or sum(n in there for n in names) >= min(2, len(names))
            or (key == home.parts.pin and town and town in compact_text(there))
            or (key == three and home.kinds.get(page) == "application_form")
            or (key == three and home.sure(three) >= _CLEAR and not home.is_mark(three))
        ):
            continue
        if key == home.parts.city and home.sure(key) >= _GUESS:
            continue
        if key == home.parts.pin and home.kinds.get(page) != "invoice":
            continue
        home.clear(key)


def _surer_third_line(home: Home) -> None:
    """ "TOWNPETTY OMALUR" read unsurely, and "Omalur (Tk)" printed on a card."""
    last = home.parts.lines[-1]
    if not home.value(last) or home.sure(last) >= 0.5:
        return
    words = {w for w in re.findall(r"[a-z]{5,}", home.value(last).lower())}
    found = {
        compact_text(i.text): i
        for i in home.own
        if i.column_key == last
        and (i.model_confidence or 0.0) >= _SURE
        and re.search(r"\((?:tk|taluk|po|vill|mandal)\)", i.text, re.IGNORECASE)
        and words & set(re.findall(r"[a-z]{5,}", i.text.lower()))
    }
    if len(found) == 1:
        item = next(iter(found.values()))
        home.put_item(last, item, item.text[: item.text.index(")") + 1])


def _own_landmark(home: Home) -> None:
    """The landmark beside this home, not the surer one of the office."""
    one, last = home.parts.lines[0], home.parts.lines[-1]
    page = home.page(one)
    sections = {
        i.section_id
        for i in home.own
        if i.column_key == one and i.page_index == page and i.section_id
    }
    marks = {compact_text(x) for x in home.parts.landmark_labels}
    everywhere = [
        i
        for i in home.observations
        if i.column_key == last
        and i.page_index == page
        and compact_text(i.pdf_label or "") in marks
    ]
    own = [i for i in everywhere if i.section_id in sections]
    pieces = [p.strip() for p in home.value(last).split(",") if p.strip()]
    if len({compact_text(i.text) for i in own}) != 1 or not pieces:
        return
    used = [
        i
        for i in everywhere
        if compact_text(i.text) == compact_text(pieces[-1])
        and i.section_id not in sections
    ]
    if used and compact_text(pieces[-1]) != compact_text(own[0].text):
        rest = [p for p in pieces[:-1] if not home.same(p, own[0].text)]
        home.put(last, ", ".join([*rest, own[0].text]), home.row[last])
    elif _NEAR_MISREAD.match(pieces[-1]) and home.same(pieces[-1], own[0].text):
        new = _NEAR_MISREAD.sub("NR ", pieces[-1])
        home.put(last, ", ".join([*pieces[:-1], new]), home.row[last])


def _street_most_say(home: Home) -> None:
    """An unsure street, spelled alike by two other papers with this door number."""
    one, two = home.parts.lines[:2]
    door, value = home.door(one), home.value(two)
    if door is None or not value or "," in value or home.sure(two) >= 0.5:
        return
    told: dict[str, dict[int, str]] = defaultdict(dict)
    count = len(value.split())
    if count < 2 or value.lower().split()[-1].strip(".") not in home.street:
        return
    for index, _, other, rest in home.whole():
        street = " ".join(rest.replace(",", " ").split()[:count])
        if (
            other == door
            and index != home.page(two)
            and home.alike(street, value) >= 0.75
        ):
            told[compact_text(street)][index] = street
    best = max(told.values(), key=len, default={})
    if len(best) >= 2:
        street = next(iter(best.values()))
        home.put(two, street.upper() if value.isupper() else street, home.row[two])


def _own_pin(home: Home) -> None:
    """The PIN code in the box of the first line, not a surer one of another box."""
    one, key = home.parts.lines[0], home.parts.pin
    lines, now = home.row[one].evidence, home.row[key].evidence
    if not lines or not now or not (section := lines[0].section_id):
        return
    if (now[0].page_index, now[0].section_id) == (lines[0].page_index, section):
        return
    found = {
        "".join(hit.groups()): item
        for item in home.own
        if item.column_key == key
        and item.page_index == lines[0].page_index
        and item.section_id == section
        and (item.model_confidence or 0.0) >= _HALF
        and (hit := _PIN.search(item.text))
    }
    if len(found) != 1:
        return
    pin, item = next(iter(found.items()))
    states = known_states()
    state = states.canonical(home.value(home.parts.state))
    if state is None or states.canonical(state_of_pin(pin) or "") != state:
        return
    # One digit apart is the same PIN code read twice: the surer reading stays.
    if edit_distance(pin, home.value(key)) > 1:
        home.put_item(key, item, pin)


def places_of_text(home: Home) -> None:
    """Town and PIN code from the text that holds all the lines of this address.

    A separate "Place" on a card is where the card was issued.
    """
    lines = [v for key in home.parts.lines if (v := home.value(key))]
    page = home.page(home.parts.lines[0])
    if not lines or page is None:
        return
    found: dict[tuple[str, str], tuple[int, TranscribedText, str]] = {}
    for index, texts in home.pages:
        for text in texts if index == page else ():
            pins = list(_PIN.finditer(text.value))
            whole = compact_text(text.value)
            if len(pins) != 1 or not all(compact_text(v) in whole for v in lines):
                continue
            before = text.value[: pins[0].start()]
            at = before.lower().rfind(lines[-1].lower())
            rest = before[at + len(lines[-1]) :] if at >= 0 else ""
            town = _NOT_TOWN.sub("", rest).strip(" ,.-:")
            if not re.fullmatch(r"[A-Za-z]{4,}(?: [A-Za-z]{3,})?", town):
                town = ""
            if known_states().canonical(town):
                town = ""
            key = compact_text(town), "".join(pins[0].groups())
            found[key] = (index, text, town)
    if len(found) != 1:
        return
    (_, pin), (index, text, town) = next(iter(found.items()))
    city, whole = home.value(home.parts.city), compact_text(text.value)
    if town and (not city or compact_text(city) not in whole):
        home.put(home.parts.city, town, (index, text))
    if home.value(home.parts.pin) != pin:
        home.put(home.parts.pin, pin, (index, text))


def _is_town(name: str, towns: Sequence[tuple[int, TranscribedText, str]]) -> bool:
    own = compact_text(name)
    return state_of_district(name) is not None or (
        len({index for index, _, other in towns if compact_text(other) == own}) > 1
    )


def _town_beside_this_house(
    home: Home, towns: Sequence[tuple[int, TranscribedText, str]]
) -> None:
    """No town yet: the one a paper names beside this house number, if others do too."""
    one, key = home.parts.lines[0], home.parts.city
    house = re.sub(r"\D", "", home.value(one))
    if len(house) < _FEW:
        return
    here = {
        index
        for index, texts in home.pages
        for t in texts
        if t.asked_field == one
        and (t.model_confidence or 0.0) >= _UNSURE
        and home.alike(re.sub(r"\D", "", t.value), house) >= _SAME
    }
    told: dict[str, dict[int, tuple[TranscribedText, str]]] = defaultdict(dict)
    for index, text, name in towns:
        if (text.model_confidence or 0.0) >= _SURE - 0.05:
            told[compact_text(name)].setdefault(index, (text, name))
    found = [p for p in told.values() if len(p) > 1 and here & set(p)]
    if len(found) == 1:
        page = min(here & set(found[0]))
        text, name = found[0][page]
        home.put(key, name, (page, text))


def _place_in_line(home: Home) -> None:
    """Still no town: "Place: Q.R. SAMPLUR (Q01)", and a line "Q.R. Sampler Colony"."""
    lines = [
        re.sub(r"\W*\bcolony\b\W*", "", v, flags=re.IGNORECASE)
        for k in home.parts.lines
        if (v := home.value(k)) and not re.search(r"\d", v)
    ]
    found: dict[str, tuple[str, int, TranscribedText]] = {}
    for index, texts in home.pages:
        for t in texts:
            name = re.sub(r"\([^)]*\)", "", t.value).strip(" .,-")
            if (
                re.search(r"\bplace\b", f"{t.section} {t.label}", re.IGNORECASE)
                and (t.model_confidence or 0.0) >= _SURE
                and re.fullmatch(r"[A-Za-z .]{5,}", name)
                and any(home.alike(name, line) >= 0.85 for line in lines)
            ):
                found.setdefault(compact_text(name), (name, index, t))
    if len(found) == 1:
        name, index, text = next(iter(found.values()))
        home.put(home.parts.city, name, (index, text))


def _town(home: Home) -> None:
    """The town as the paper with this PIN code, or the surest reading, has it."""
    key, pin = home.parts.city, home.value(home.parts.pin)
    now = home.value(key)
    towns = [
        (index, t, name)
        for index, texts in home.pages
        for t in texts
        if t.asked_field == key
        and (name := t.value.split("/")[-1].strip(" .,-"))
        and re.fullmatch(r"[A-Za-z .]{4,}", name)
    ]
    if not now:
        page = home.page(home.parts.lines[0])
        for index, text, name in towns:
            again = {i for i, _, n in towns if compact_text(n) == compact_text(name)}
            if (
                len(again) > 1
                and page in again
                and (text.model_confidence or 0.0) >= _SURE
            ):
                home.put(key, name, (index, text))
                return
        _town_beside_this_house(home, towns)
        if not home.value(key):
            _place_in_line(home)
        return
    known = normalise_place(now) in big_cities() or state_of_district(now) is not None
    if home.sure(key) < 0.7 and not known:
        better = {
            compact_text(name): (index, text, name)
            for index, text, name in towns
            if (text.model_confidence or 0.0) >= _SURE
            and home.alike(name, now) >= 0.75
            and compact_text(name) != compact_text(now)
            and _is_town(name, towns)
        }
        if len(better) == 1:
            index, text, name = next(iter(better.values()))
            home.keep(key, name, index + 1)
            return
    if home.sure(key) < 0.5 and not known:
        named: dict[str, list[tuple[int, TranscribedText]]] = defaultdict(list)
        state = known_states().canonical(home.value(home.parts.state))
        for index, texts in home.pages:
            for t in texts:
                if (
                    str(t.asked_field).startswith("address")
                    and (t.model_confidence or 0.0) >= 0.4
                ):
                    for word in re.findall(r"[A-Za-z]{5,}", t.value):
                        if state and district_named(word, state):
                            named[word.capitalize()].append((index, t))
        most = sorted(named, key=lambda w: -len({i for i, _ in named[w]}))
        if (
            most
            and len({i for i, _ in named[most[0]]}) > 1
            and (
                len(most) == 1
                or len({i for i, _ in named[most[0]]})
                > len({i for i, _ in named[most[1]]})
            )
        ):
            home.keep(key, most[0], named[most[0]][0][0] + 1)
            return
    with_pin = {
        i.page_index
        for i in home.own
        if i.column_key == home.parts.pin and compact_text(i.text) == pin
    }
    page = home.page(key)
    if pin and not known and page is not None and page not in with_pin:
        beside = {
            compact_text(n): (i, t, n)
            for i, t, n in towns
            if i in with_pin
            and i == home.page(home.parts.lines[1])
            and (t.model_confidence or 0.0) >= _SURE
        }
        if len(beside) == 1 and compact_text(now) not in beside:
            index, text, name = next(iter(beside.values()))
            home.keep(key, name, index + 1)


def _state(home: Home) -> None:
    """A state that is not that of the PIN code, or none: take the one read with it."""
    key, pin = home.parts.state, home.value(home.parts.pin)
    states = known_states()
    right = states.canonical(state_of_pin(pin) or "") if pin else None
    now = states.canonical(home.value(key))
    if right is None or now == right:
        return
    if home.value(key) and now is None:
        return
    door = home.door(home.parts.lines[0])
    first = compact_text(home.value(home.parts.lines[0]))
    for index, texts in home.pages:
        here = [compact_text(t.value) for t in texts]
        if not any(pin in v or (len(first) >= _LONG and first in v) for v in here):
            continue
        for t in texts:
            words = re.findall(r"[A-Za-z]+", t.value)
            pairs = [
                *words,
                *(" ".join(p) for p in zip(words, words[1:], strict=False)),
            ]
            name = next((w for w in pairs if states.canonical(w) == right), None)
            own = pin in compact_text(t.value) or str(t.asked_field).startswith(
                "address"
            )
            if name and len(name) > _FEW and own and (t.model_confidence or 0) >= _SURE:
                home.put(key, name, (index, t))
                return
    beside = {home.page(k) for k in (*home.parts.lines, home.parts.pin)}
    if now is not None and door is not None and home.page(key) not in beside:
        home.clear(key)
