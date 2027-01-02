"""The home address of the first row, with every part in its own cell.

The mapping takes each cell from its surest reading, so two papers can end up in one
address. Each rule here looks at what the papers of the file say; only with
--ask-fields, and a changed cell always asks for a check.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from torus.config.schemas import AddressParts, TemplateConfig
from torus.core.models import Evidence, FieldValue, TranscribedText
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.answers import edit_distance
from torus.mapping.llm_mapper import is_secondary
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.service.address_papers import compare_papers
from torus.service.chosen import choose
from torus.service.form_rows import rows_of_the_form
from torus.service.home_places import places_of_text, sort_places
from torus.validate.lookup import known_states

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]
_Place = tuple[int, TranscribedText]

_SURE = 0.9
_UNSURE = 0.8
_LIKE = 0.72
_LONG = 6
_PAPERS = 4
_FEW = 3
_WORDS = 5
_PIN = re.compile(r"(?<!\d)([1-9]\d{2})\s?(\d{3})(?!\d)")
_DOOR = re.compile(
    r"\W*(?:r/?o\W*)?(?:(?:door|house|plot|flat|new|h|d)?\W*no\W*)?"
    r"((?:[a-z]\W?)?\d+(?:\s?[/-]\s?\w+)*)(?=[\s,.]|$)[\s,.]*",
    re.IGNORECASE,
)
_LABEL = re.compile(
    r"\baddress\W*(?P<door>\d[\w/-]*)\s+(?P<street>.+?)\s*\bcity\b.*?"
    r"(?:\blandmark\b[\s:.]*(?P<mark>.*?))?\bpin\W*code\W*(?P<pin>\d{3}\s?\d{3})",
    re.IGNORECASE | re.DOTALL,
)
_ZONE = re.compile(r"[a-z]{3}[\s.\-]+(\d{1,2})\W*$", re.IGNORECASE)
_DISTRICT = re.compile(r"(.{4,}?)[\s,.(]*\b(?:dt|dist|district|d\.t)\b\W*", re.I)
_DIST_MARK = re.compile(r"\bdist\b.*$", re.IGNORECASE)
NOTE = "TAKEN FROM PAGE {page}, WHICH SHOWS THIS ADDRESS"


def one_home(
    pages: Pages,
    rows: Sequence[Row],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    kinds: Mapping[int, str | None],
    every: Pages,
) -> list[Row]:
    parts = template.address_parts
    if parts is None or not rows or parts.lines[0] not in rows[0]:
        return list(rows)
    home = Home(pages, dict(rows[0]), observations, template, parts, kinds)
    home.on_most_papers(every)
    home.label_copy()
    home.clear_copy()
    home.line_of_same_page()
    home.stray_line()
    home.area_twice()
    home.area_beside_city()
    home.district_as_city()
    home.town_as_line()
    home.printed_spelling()
    home.pin_of_copy()
    sort_places(home)
    choose(home)
    compare_papers(home)
    others = []
    for row in rows[1:]:
        other = Home(pages, dict(row), observations, template, parts, kinds)
        places_of_text(other)
        others.append(other.row)
    for key in template.same_person_names:
        before = rows[0][key].value if key in rows[0] else None
        for row in others:
            if before and key in row and row[key].value == before:
                row[key] = home.row[key]
    return rows_of_the_form([home.row, *others], every, parts)


def _alike(left: str, right: str) -> float:
    return SequenceMatcher(None, compact_text(left), compact_text(right)).ratio()


def _same_words(left: str, right: str) -> bool:
    short, long = sorted((compact_text(left), compact_text(right)), key=len)
    return (len(short) >= 2 and short in long) or _alike(left, right) >= _LIKE


def _door(text: str) -> tuple[str, str] | None:
    """The door number in short form, and the words behind it."""
    hit = _DOOR.match(text)
    if hit is None or _PIN.fullmatch(hit[1]):
        return None
    return re.sub(r"[^\w/]", "", hit[1]).lower(), text[hit.end() :]


class Home:
    def __init__(
        self,
        pages: Pages,
        row: dict[str, FieldValue],
        observations: Sequence[FieldObservation],
        template: TemplateConfig,
        parts: AddressParts,
        kinds: Mapping[int, str | None],
    ) -> None:
        self.pages, self.row, self.template = pages, row, template
        self.parts, self.kinds = parts, kinds
        self.observations = observations
        self.street = {w.casefold() for w in parts.street_words} | {"nagar"}
        keys = {*parts.lines, parts.city, parts.pin, parts.state}
        self.own = [
            item
            for item in observations
            if item.column_key in keys
            and item.doubt is None
            and (spec := template.field(item.column_key)) is not None
            and not is_secondary(item, template, spec)
        ]

    def clear(self, key: str) -> None:
        self.put(key, "", self.row[key])

    def door(self, key: str) -> str | None:
        cut = _door(self.value(key))
        return cut[0] if cut else None

    def is_mark(self, key: str) -> bool:
        """Its words stood at a printed "Landmark" or begin with "near"."""
        first = self.value(key).lower().split(" ")[0].strip(".")
        return first in {w.split()[0] for w in self.parts.landmark_words}

    @staticmethod
    def alike(left: str, right: str) -> float:
        return _alike(left, right)

    @staticmethod
    def same(left: str, right: str) -> bool:
        return _same_words(left, right)

    def value(self, key: str) -> str:
        return str(self.row[key].value or "") if key in self.row else ""

    def page(self, key: str) -> int | None:
        found = self.row[key].evidence if key in self.row else []
        return found[0].page_index if found else None

    def sure(self, key: str) -> float:
        """How surely the words of a cell were read on its own page."""
        return max(
            (
                item.model_confidence or 0.0
                for item in self.own
                if item.page_index == self.page(key)
                and _same_words(item.text, self.value(key))
            ),
            default=0.0,
        )

    def put(self, key: str, value: str, place: _Place | FieldValue) -> None:
        if key not in self.row:
            return
        if isinstance(place, FieldValue):
            evidence, page = place.evidence, None
        else:
            index, text = place
            page = index + 1
            evidence = [
                Evidence(
                    region_id=f"home:{index}:{key}",
                    page_index=index,
                    bbox=text.value_box or text.piece,
                    pdf_label=text.label or None,
                    localization_method=None,
                    section_id=text.section or None,
                )
            ]
        self.row[key] = self.row[key].model_copy(
            update={
                "value": value.strip(" ,.") or None,
                "evidence": evidence if value else [],
                "status": FieldStatus.NEEDS_REVIEW,
                "reason": NOTE.format(page=page) if page else "ADDRESS PARTS SORTED",
            }
        )

    def keep(self, key: str, value: str, page: int) -> None:
        """The same address spelled as on ``page``: it still comes from its own one."""
        near = (self.row[k] for k in (key, *self.parts.lines) if k in self.row)
        cell = next((c for c in near if c.evidence), None)
        if cell is not None:
            self.put(key, value, cell)
            self.row[key] = self.row[key].model_copy(
                update={"reason": NOTE.format(page=page)}
            )

    def shaky(self, key: str) -> bool:
        """Every reading of these words failed the closer look."""
        marks = [
            i.second_look
            for i in self.own
            if i.column_key == key and _alike(i.text, self.value(key)) >= _LIKE
        ]
        return bool(marks) and all(m in ("not_found", "unclear") for m in marks)

    def whole(
        self, pages: Pages | None = None
    ) -> list[tuple[int, TranscribedText, str, str]]:
        """Texts that begin with a door number: page, text, door, the rest."""
        return [
            (index, text, *cut)
            for index, texts in (self.pages if pages is None else pages)
            for text in texts
            if text.second_look != "not_found"
            and str(text.asked_field).startswith("address")
            and (cut := _door(text.value))
        ]

    def on_most_papers(self, every: Pages) -> None:
        """The address that many papers show, not one that a single paper shows."""
        line, *_ = self.parts.lines
        if self.sure(line) >= _SURE:
            return
        now = _door(self.value(line))
        seen = self.whole()
        papers: dict[str, set[int]] = {}
        for index, _, door, rest in seen:
            if sum(c.isalpha() for c in rest) >= _LONG:
                papers.setdefault(door, set()).add(index)
        if not papers:
            return
        door = max(papers, key=lambda d: len(papers[d]))
        if (
            len(papers[door]) < _PAPERS
            or sum(len(v) == len(papers[door]) for v in papers.values()) > 1
            or (now is not None and (now[0] == door or len(papers.get(now[0], ())) > 1))
        ):
            return
        copies = [
            (index, text, rest)
            for index, text, other, rest in self.whole(every)
            if other == door
            and (text.model_confidence or 0.0) >= _SURE
            and rest.count(",") >= _FEW - 1
        ]
        if not copies:
            return
        index, text, rest = max(
            copies, key=lambda c: (c[2].count(","), c[1].model_confidence or 0.0)
        )
        place = (index, text)
        pieces = [p.strip(" .") for p in _PIN.sub("", rest).split(",") if p.strip(" .")]
        state = next(
            (
                p.strip(" -")
                for p in pieces[1:]
                if known_states().canonical(p.strip(" -"))
            ),
            None,
        )
        middle = [
            p for p in pieces[1:] if known_states().canonical(p.strip(" -")) is None
        ]
        if not middle:
            return
        city = _DIST_MARK.sub("", middle[-1]).strip(" -:.")
        self.put(line, door.upper(), place)
        self.put(self.parts.lines[1], pieces[0], place)
        self.put(self.parts.lines[2], ", ".join(middle[:-1]), place)
        self.put(self.parts.city, city, place)
        if state:
            self.put(self.parts.state, state, place)
        self._pin_of_zone(door, place)

    def _pin_of_zone(self, door: str, place: _Place) -> None:
        """ "Town-11" on the other papers tells which PIN code is this one."""
        zones = Counter(
            int(hit[1])
            for _, _, other, rest in self.whole()
            if other == door and (hit := _ZONE.search(rest))
        )
        pins = {
            "".join(hit.groups()): (index, text)
            for index, texts in self.pages
            for text in texts
            if (text.model_confidence or 0.0) >= _SURE
            and (hit := _PIN.search(text.value))
        }
        fits = [p for p in pins if zones and int(p[3:]) == zones.most_common(1)[0][0]]
        if len(fits) == 1:
            self.put(self.parts.pin, fits[0], pins[fits[0]])
        elif hit := _PIN.search(place[1].value):
            self.put(self.parts.pin, "".join(hit.groups()), place)

    def label_copy(self) -> None:
        """Typed labels of home reports: one is unsure as a whole, two that agree
        on the door number are not.
        """
        one, two, three = self.parts.lines[:3]
        pin = self.value(self.parts.pin)
        if not pin or self.sure(one) >= _UNSURE:
            return
        found: dict[str, list[tuple[int, TranscribedText, str, str]]] = {}
        for index, texts in self.pages:
            for text in texts:
                if "residen" not in f"{text.section} {text.label}".lower():
                    continue
                hit = _LABEL.search(f"{text.label} {text.value}")
                if hit and edit_distance(re.sub(r"\D", "", hit["pin"]), pin) <= 1:
                    found.setdefault(hit["door"].lower(), []).append(
                        (index, text, hit["street"], hit["mark"] or "")
                    )
        for door, labels in found.items():
            if len({index for index, *_ in labels}) < 2:
                continue
            index, _, street, mark = max(
                labels, key=lambda x: x[1].model_confidence or 0.0
            )
            self.keep(one, door.upper(), index + 1)
            self.keep(two, street, index + 1)
            if mark.strip(" ,.:"):
                self.keep(three, mark, index + 1)
            return

    def clear_copy(self) -> None:
        """The same address in print, one line under the other, without a form."""
        one, two, three = self.parts.lines[:3]
        if self.sure(one) >= _UNSURE or not self.value(two):
            return
        now = _door(self.value(one)) or _door(
            next(
                (
                    i.text
                    for i in self.own
                    if i.column_key == one and i.page_index == self.page(two)
                ),
                "",
            )
        )
        if now is None:
            return
        lines = [self.value(two), self.value(three)]
        areas = [
            p for line in lines for p in line.split(",") if len(p.strip()) >= _LONG
        ]
        for index, texts in self.pages:
            for at, text in enumerate(texts):
                cut = _door(text.value)
                if cut is None or index == self.page(two) or len(cut[1]) < _LONG:
                    continue
                block = [text]
                for other in texts[at + 1 : at + 4]:
                    if compact_text(other.section) != compact_text(text.section):
                        break
                    block.append(other)
                    if _PIN.search(other.value):
                        break
                if any((t.model_confidence or 0.0) < _SURE for t in block):
                    continue
                body = [t.value for t in block[1:]]
                # Each line stands alone; a whole address in one text is not cut here.
                if len(body) < 2 and not self._ends_in_town(body):
                    continue
                if _PIN.search(text.value) or any(
                    v.count(",") > 1
                    or _door(v)
                    or not re.search(r"[A-Za-z]{3}", v)
                    or len(v.split()) > _WORDS
                    or any(known_states().canonical(w) for w in _parts_of(v))
                    for v in body
                ):
                    continue
                pin = next((p for v in body if (p := _PIN.search(v))), None)
                same_pin = pin and "".join(pin.groups()) == self.value(self.parts.pin)
                same_area = any(
                    compact_text(a) in compact_text(v) for a in areas for v in body
                )
                digits = re.match(r"\d+", now[0])
                if not (
                    (same_area and cut[0] == now[0])
                    or (same_pin and digits and cut[0].startswith(digits[0]))
                ):
                    continue
                self._take_copy((index, text), cut[1], body)
                return

    def _ends_in_town(self, body: Sequence[str]) -> bool:
        town = compact_text(self.value(self.parts.city))
        return bool(town and body and compact_text(body[-1]).endswith(town))

    def _take_copy(self, place: _Place, street: str, body: list[str]) -> None:
        one, two, three = self.parts.lines[:3]
        door = _DOOR.match(place[1].value)
        assert door is not None
        city = self.value(self.parts.city)
        rest = [
            re.sub(rf"[\s,]*\b{re.escape(city)}\b\W*$", "", _PIN.sub("", v), flags=re.I)
            if city
            else _PIN.sub("", v)
            for v in body
        ]
        rest = [v.strip(" ,.-") for v in rest if v.strip(" ,.-")]
        page = place[0] + 1
        self.keep(one, door[1], page)
        self.keep(two, ", ".join([street.strip(" ,."), *rest[:-1]]), page)
        if rest:
            self.keep(three, rest[-1], page)

    def line_of_same_page(self) -> None:
        """An unsure first line beside a second one from a page that has both."""
        one, two = self.parts.lines[:2]
        page = self.page(two)
        if page is None or page == self.page(one) or re.search(r"\d", self.value(one)):
            return
        sections = {
            i.section_id
            for i in self.own
            if i.column_key == two
            and i.page_index == page
            and _alike(i.text, self.value(two)) >= _LIKE
        }
        found = [
            i
            for i in self.own
            if i.column_key == one
            and i.page_index == page
            and i.section_id in sections
            and (i.model_confidence or 0.0) > self.sure(one)
            and (i.model_confidence or 0.0) >= _SURE
            and re.search(r"\d", i.text)
            and sum(ch.isalnum() for ch in i.text) >= _FEW
        ]
        if len({compact_text(i.text) for i in found}) != 1:
            return
        if self.sure(one) >= _UNSURE:
            door = _door(found[0].text)
            papers = {index for index, _, d, _ in self.whole() if door and d == door[0]}
            if len(papers) < 2:
                return
        self.put_item(
            one, found[0], re.sub(r"^\W*d\W*no\W*", "", found[0].text, flags=re.I)
        )

    def put_item(self, key: str, item: FieldObservation, value: str) -> None:
        self.put(
            key,
            value,
            (
                item.page_index,
                TranscribedText(
                    section=item.section_id or "",
                    label=item.pdf_label or "",
                    value=item.text,
                    piece=item.bbox,
                ),
            ),
        )

    def stray_line(self) -> None:
        """A third line from a paper that shows nothing else of this address."""
        one, two = (self.page(key) for key in self.parts.lines[:2])
        last = self.parts.lines[-1]
        other = self.page(last)
        if one is None or one != two or other in (None, one):
            return
        labels = {compact_text(x) for x in self.parts.landmark_labels}
        if any(
            compact_text(i.pdf_label or "") in labels
            and compact_text(i.text) in compact_text(self.value(last))
            for i in self.own
        ):
            return
        names = re.findall(
            r"[a-z]{4,}|\d[\d/-]{3,}",
            " ".join(map(self.value, self.parts.lines[:2])).lower(),
        )
        there = " ".join(
            t.value.lower()
            for index, texts in self.pages
            if index == other
            for t in texts
        )
        here = " ".join(
            compact_text(t.value)
            for index, texts in self.pages
            if index == one
            for t in texts
        )
        if (
            names
            and not any(n in there for n in names if n not in self.street)
            and compact_text(self.value(last)) not in here
        ):
            self.put(last, "", self.row[last])

    def area_twice(self) -> None:
        """ "Park Street, Lake Area" above "Lake Area, Town 68": each in one line."""
        line, last = self.parts.lines[-2:]
        street, *area = [
            p.strip() for p in self.value(line).split(",") if p.strip()
        ] or [""]
        below = compact_text(self.value(last))
        if (
            area
            and set(re.findall(r"[a-z]+", street.lower())) & self.street
            and all(compact_text(p) in below for p in area)
        ):
            self.put(last, ", ".join(area), self.row[last])
            self.put(line, street, self.row[line])

    def area_beside_city(self) -> None:
        """ "Lake Area," and then "Town 600 005.": the town stands with the PIN."""
        key, last = self.parts.city, self.parts.lines[-1]
        now = compact_text(self.value(key))
        if not now:
            return
        for index, texts in self.pages:
            for area, town in zip(texts, texts[1:], strict=False):
                hit = _PIN.search(town.value)
                name = town.value[: hit.start()].strip(" ,.-") if hit else ""
                if (
                    compact_text(area.value) != now
                    or not area.value.rstrip().endswith(",")
                    or compact_text(area.section) != compact_text(town.section)
                    or min(area.model_confidence or 0, town.model_confidence or 0)
                    < _SURE
                    or not name.replace(" ", "").isalpha()
                ):
                    continue
                if not self.value(last) or self.shaky(last):
                    self.put(last, area.value, (index, area))
                self.put(key, name, (index, town))
                return

    def district_as_city(self) -> None:
        """ "Lake Dt" is the district; the taluk beside it is the third line."""
        key, last = self.parts.city, self.parts.lines[-1]
        hit = _DISTRICT.fullmatch(self.value(last).strip())
        if hit is None or "," in hit[1] or self.value(key):
            return
        cell = self.row[last]
        others = [
            i
            for i in self.own
            if i.column_key == last
            and i.page_index == self.page(last)
            and compact_text(i.text) != compact_text(self.value(last))
            and (i.model_confidence or 0.0) >= _SURE
        ]
        self.put(key, hit[1], cell)
        if len(others) == 1:
            self.put_item(last, others[0], others[0].text)
        else:
            self.put(last, "", cell)

    def town_as_line(self) -> None:
        """A line that is only the town, which the same file names surely."""
        key = self.parts.city
        if self.value(key):
            return
        towns = [
            (index, text, name)
            for index, texts in self.pages
            if self.kinds.get(index) == "application_form"
            for text in texts
            if compact_text(text.label) in ("place", "city", "town")
            and (text.model_confidence or 0.0) >= 0.95
            and (name := re.split(r"\s+-\s+|\d", text.value)[0].strip(" .,-"))
            and len(compact_text(name)) >= _LONG
        ]
        for line in self.parts.lines:
            own = self.value(line)
            for index, text, name in towns:
                if own and "," not in own and _alike(own, name) >= 0.85:
                    self.put(key, name, (index, text))
                    self.put(line, "", (index, text))
                    return

    def printed_spelling(self) -> None:
        """One misread word of an unsure line, as the same address in print has it."""
        pin = self.value(self.parts.pin)
        for line in self.parts.lines:
            value = self.value(line)
            numbers = set(re.findall(r"\d+", value))
            if not value or not numbers or not pin or self.sure(line) >= _UNSURE:
                continue
            for index, texts in self.pages:
                for text in texts:
                    hit = _PIN.search(text.value)
                    if (
                        index == self.page(line)
                        or (text.model_confidence or 0.0) < _SURE
                        or hit is None
                        or "".join(hit.groups()) != pin
                        or not numbers <= set(re.findall(r"\d+", text.value))
                    ):
                        continue
                    printed = re.findall(r"[A-Za-z]{5,}", text.value)
                    new = _as_printed(value, printed)
                    if new != value:
                        self.keep(line, new, index + 1)
                        value = new

    def pin_of_copy(self) -> None:
        """One wrong digit in a doubted PIN code of an address that is also typed."""
        pin, door = self.value(self.parts.pin), _door(self.value(self.parts.lines[0]))
        doubted = any(
            i.column_key == self.parts.pin
            and i.second_look in ("changed", "doubted", "unclear")
            and i.page_index == self.page(self.parts.pin)
            for i in self.own
        )
        if not doubted or door is None:
            return
        names = re.findall(
            r"[a-z]{5,}", " ".join(map(self.value, self.parts.lines)).lower()
        )
        found: dict[str, _Place] = {}
        for index, text, other, rest in self.whole():
            hit = _PIN.search(rest)
            if (
                hit
                and other == door[0]
                and (text.model_confidence or 0.0) >= _SURE
                and any(name in rest.lower() for name in names)
            ):
                found["".join(hit.groups())] = (index, text)
        if len(found) == 1 and edit_distance(pin, next(iter(found))) == 1:
            new, (index, _) = next(iter(found.items()))
            self.keep(self.parts.pin, new, index + 1)


def _parts_of(text: str) -> list[str]:
    return [p.strip(" .-") for p in re.split(r"[,\d]|\s-\s", text) if p.strip(" .-")]


def _as_printed(value: str, printed: Sequence[str]) -> str:
    return re.sub(r"[A-Za-z]{5,}", lambda m: _closest(m[0], printed), value)


def _closest(word: str, printed: Sequence[str]) -> str:
    if word.lower() in {p.lower() for p in printed}:
        return word
    near = [
        p
        for p in dict.fromkeys(printed)
        if len(p) == len(word)
        and edit_distance(p.lower(), word.lower()) <= len(word) // 3
    ]
    return (near[0].upper() if word.isupper() else near[0]) if len(near) == 1 else word
