"""What one part of a file proves about another (only with --ask-fields).

A paper that prints the loan number of this file beside a name says who the customer
is, and a spelling that many pages share is better than one that a single page shows.
Every value was read somewhere in the file; nothing is worked out.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher

from torus.config.schemas import TemplateConfig
from torus.core.models import FieldValue, TranscribedText, ValidationContext
from torus.core.protocols import Row
from torus.core.types import FieldStatus
from torus.mapping.answers import edit_distance
from torus.mapping.llm_mapper import is_secondary
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.validate.lookup import known_states
from torus.validate.registry import run_validators

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

_LOAN_NUMBER = re.compile(r"\d{8,}")
_ACCOUNT = re.compile(
    r"\W*\b(?:a\s*/?\s*c|account|loan)\b.*$", re.IGNORECASE | re.DOTALL
)
_BORROWER = re.compile(r"\bborrower\W?s name\b", re.IGNORECASE)
_INSURED = re.compile(r"\binsured\b", re.IGNORECASE)
_PIN = re.compile(r"(?<!\d)(\d{3}\s?\d{3})(?!\d)")
_WORD = re.compile(r"[A-Za-z]{8,}")
_DOOR_AND_STREET = re.compile(
    r"(?:(?:h|d)\W*no\W*)?(\d[\d\s/\-]*),\s*([A-Za-z][A-Za-z .]{4,40})", re.IGNORECASE
)
_RELATION = re.compile(r"\s+(?:son|wife|daughter)\s*(?:/|of\b).*$", re.IGNORECASE)
_BRANCH = re.compile(r"(?:.*/\s*)?branch(?: name| code)?\W*", re.IGNORECASE)
_ASSETS = re.compile(r"propert|asset|security")
_NUMBER_AND_STREET = re.compile(r"\W*(\d{2,4})\W+([A-Za-z]{6,})")
_RATION_CARD = re.compile(
    r"(?<!\d)(\d{2}/[A-Z]/\d{7})\W*(?:R\W?C\b|ration)", re.IGNORECASE
)
_RATION_CARD_ALONE = re.compile(r"\W*(\d{2}/[A-Z]/\d{6,7})(?:/\d+)?\W*")
_SURE = 0.95
_CLEAR = 0.8
_ALIKE = 0.7
_MANY = 3


def proven(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str,
) -> list[FieldObservation]:
    """``pages`` are all pages of the file, printed policies included."""
    observations = [_name_alone(item, template) for item in observations]
    found = _named_beside_loan_number(pages, observations, template, file_stem)
    if found is None:
        found = _name_on_most_pages(observations, template)
    found = _town_of_property(found, template)
    found = _rate_without_label(found, template)
    found = _mobile_one_digit_apart(found, template)
    found = _street_behind_door(pages, found, template)
    found = _number_in_street(found, template)
    found = _same_home_twice(found, template)
    found = [*found, *_ration_card_shown(pages, found, template)]
    return _streets_and_towns(pages, found, template)


def _town_of_property(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Where the land or the bank lies, only when nothing else tells the town."""
    parts = template.address_parts
    towns = {parts.city, parts.state, parts.pin} if parts else set()
    note = "THIS IS WHERE THE PROPERTY OR THE BANK LIES"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if item.column_key in towns
        and (
            _ASSETS.search(item.section_id or "")
            or _BRANCH.fullmatch(item.pdf_label or "")
        )
        else item
        for item in observations
    ]


def _rate_without_label(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A number without a label is the rate only when no loan paper labels one."""
    rates = {f.key for f in template.fields if "interest_rate" in f.validators}

    def labelled(item: FieldObservation) -> bool:
        return any(ch.isalpha() for ch in (item.pdf_label or "").split("(no label)")[0])

    told = any(
        item.column_key in rates
        and labelled(item)
        and item.page_type not in (None, "application_form", "other")
        and not item.doubtful_page
        and (item.model_confidence or 0.0) >= _SURE
        and re.search(r"\d\.\d", item.text)
        for item in observations
    )
    note = "ANOTHER PAPER LABELS THE RATE"
    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if told
        and item.column_key in rates
        and not labelled(item)
        and item.page_type != "sanction_letter"
        else item
        for item in observations
    ]


def _mobile_one_digit_apart(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Home and office box with one digit apart: one number, and the home box counts."""
    spec = next((f for f in template.fields if "indian_mobile" in f.validators), None)
    if spec is None:
        return list(observations)
    homes = [
        i
        for i in observations
        if i.column_key == spec.key
        and re.search(r"residen|home", i.section_id or "")
        and not is_secondary(i, template, spec)
        and (i.model_confidence or 0.0) >= _SURE
        and all(c.passed for c in i.validator_results)
    ]
    others = [
        compact_text(i.text)
        for i in observations
        if i.column_key == spec.key
        and not re.search(r"residen|home|office", i.section_id or "")
        and compact_text(i.text).isdigit()
    ]

    def misread(number: str) -> bool:
        """A third place that is nearer to the office number speaks for that one."""
        return any(
            edit_distance(home, number) == 1
            and all(
                edit_distance(home, other) <= edit_distance(number, other)
                for other in others
            )
            for home in (compact_text(h.text) for h in homes)
        )

    note = "ONE DIGIT APART FROM THE NUMBER IN THE HOME BOX"
    return [
        i.model_copy(update={"doubt": i.doubt or note})
        if i.column_key == spec.key
        and "office" in (i.section_id or "")
        and misread(compact_text(i.text))
        else i
        for i in observations
    ]


def _street_behind_door(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "H.No. 12-34, Market Street": the street, when no page gives one by itself."""
    parts = template.address_parts
    spec = template.field(parts.lines[1]) if parts else None
    if parts is None or spec is None:
        return list(observations)
    doors = {
        re.sub(r"\D", "", i.text)
        for i in observations
        if i.column_key == parts.lines[0]
        and not i.doubtful_page
        and i.doubt is None
        and (i.model_confidence or 0.0) >= _SURE
    }
    if any(
        i.column_key == spec.key
        and not i.doubtful_page
        and (i.model_confidence or 0.0) >= 0.5
        for i in observations
    ):
        return list(observations)
    for index, texts in pages:
        for text in texts:
            found = _DOOR_AND_STREET.fullmatch(text.value.strip())
            beside = next(
                (
                    i
                    for i in observations
                    if i.page_index == index and not i.doubtful_page
                ),
                None,
            )
            if (
                found is not None
                and beside is not None
                and text.asked_field in parts.lines
                and (text.model_confidence or 0.0) >= 0.8
                and re.sub(r"\D", "", found[1]) in doors
            ):
                context = ValidationContext(
                    column_key=spec.key, document_id="same-file"
                )
                new = beside.model_copy(
                    update={
                        "column_key": spec.key,
                        "pdf_label": text.label or "(no label)",
                        "text": found[2].strip(),
                        "section_id": None,
                        "doubt": None,
                        "off_route": False,
                        "second_look": None,
                        "model_confidence": text.model_confidence,
                        "validator_results": run_validators(
                            spec.validators, found[2].strip(), context
                        ),
                    }
                )
                return [*observations, new]
    return list(observations)


def _name_alone(item: FieldObservation, template: TemplateConfig) -> FieldObservation:
    """ "Asha son/wife/daughter of" is the name and the words printed after it."""
    name = _RELATION.sub("", item.text).strip(" -:,")
    if item.column_key not in template.same_person_names or len(name) < _MANY:
        return item
    return item if name == item.text else item.model_copy(update={"text": name})


def _named_beside_loan_number(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str,
) -> list[FieldObservation] | None:
    number = _LOAN_NUMBER.match(file_stem)
    if number is None or not template.same_person_names:
        return None
    names: list[tuple[int, TranscribedText, str]] = []
    policies: set[int] = set()
    for index, texts in pages:
        shown = any(number[0] in re.sub(r"\D", "", t.value) for t in texts)
        for text in texts:
            if not shown or text.asked_field not in template.same_person_names:
                continue
            if (text.model_confidence or 0.0) < _SURE:
                continue
            heading = f"{text.section} {text.label}"
            if _INSURED.search(heading) and number[0] in re.sub(r"\D", "", text.value):
                policies.add(index)
                names.append((index, text, _ACCOUNT.sub("", text.value)))
            elif _BORROWER.search(heading):
                names.append((index, text, text.value))
    names = [(i, t, n.strip(" -:,.")) for i, t, n in names]
    names = [entry for entry in names if len(compact_text(entry[2])) >= _MANY]
    if len({compact_text(name) for _, _, name in names}) != 1:
        return None
    index, text, name = names[0]
    result = _settled(
        observations,
        template,
        {key: (index, text, name) for key in template.same_person_names},
        "ANOTHER PAGE NAMES THE BORROWER BESIDE THE LOAN NUMBER",
    )
    return _insured_address(pages, result, template, policies)


def _insured_address(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    policies: set[int],
) -> list[FieldObservation]:
    """State and PIN code typed under "Insured" on the policy for this loan."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    answers: dict[str, dict[str, tuple[int, TranscribedText, str]]] = {
        parts.pin: {},
        parts.state: {},
    }
    for index, texts in pages:
        if index not in policies:
            continue
        for text in texts:
            if (
                compact_text(text.section) != "insured"
                or (text.model_confidence or 0.0) < 0.9
            ):
                continue
            for pin in _PIN.findall(text.value)[-1:]:
                plain = "".join(pin.split())
                answers[parts.pin].setdefault(plain, (index, text, plain))
                for piece in re.split(r"[,.:;\-\d]+", text.value):
                    state = known_states().canonical(piece.strip())
                    if state:
                        answers[parts.state].setdefault(
                            state, (index, text, piece.strip())
                        )
    told = {
        key: next(iter(values.values()))
        for key, values in answers.items()
        if len(values) == 1
    }
    return _settled(
        observations, template, told, "THE INSURANCE POLICY OF THIS LOAN SAYS OTHERWISE"
    )


def _settled(
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    answers: dict[str, tuple[int, TranscribedText, str]],
    note: str,
) -> list[FieldObservation]:
    """Each answer as an observation; other main answers of its column are doubted."""
    result: list[FieldObservation] = []
    for item in observations:
        answer = answers.get(item.column_key)
        spec = template.field(item.column_key)
        if (
            answer is not None
            and spec is not None
            and compact_text(item.text) != compact_text(answer[2])
            and not is_secondary(item, template, spec)
        ):
            item = item.model_copy(update={"doubt": item.doubt or note})
        result.append(item)
    for key, (index, text, value) in answers.items():
        spec = template.field(key)
        if spec is None:
            continue
        context = ValidationContext(column_key=key, document_id="same-file")
        result.append(
            FieldObservation(
                column_key=key,
                region_id=f"proof:{index}:{key}",
                page_index=index,
                bbox=text.value_box or text.piece,
                pdf_label=text.label or "(no label)",
                text=value,
                confidence=0.0,
                anchored=True,
                page_type=spec.look_in[0] if spec.look_in else None,
                validator_results=run_validators(spec.validators, value, context),
                model_confidence=text.model_confidence,
            )
        )
    return result


def _name_on_most_pages(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """One spelling on at least three pages and on twice as many as any other."""
    seen: dict[str, set[int]] = defaultdict(set)
    for item in observations:
        if item.column_key in template.same_person_names and not item.doubtful_page:
            seen[compact_text(item.text)].add(item.page_index)
    if not seen:
        return list(observations)
    best = max(seen, key=lambda name: len(seen[name]))
    others = [len(at) for name, at in seen.items() if name != best]
    many = len(seen[best]) >= _MANY and len(seen[best]) >= 2 * max(others, default=0)
    if not many:
        kinds: dict[str, set[bool]] = defaultdict(set)
        for item in observations:
            if (
                item.column_key in template.same_person_names
                and not item.doubtful_page
                and (item.model_confidence or 0.0) >= _SURE
            ):
                kinds[compact_text(item.text)].add(item.page_type == "id_card")
        agreed = [name for name, at in kinds.items() if len(at) == 2]  # noqa: PLR2004
        # A surname alone is part of the whole name.
        agreed = [n for n in agreed if not any(n in o and n != o for o in agreed)]
        if len(agreed) != 1:
            return list(observations)
        best = agreed[0]
    held = {i.column_key for i in observations if compact_text(i.text) == best}
    note = "ANOTHER SPELLING IS ON MORE PAGES"
    full = next(i.text for i in observations if compact_text(i.text) == best)

    def shorter(text: str) -> bool:
        """ "N. A. Menon" beside "Nalini Asha Menon"."""
        words, whole = text.casefold().split(), full.casefold().split()
        return (
            not many
            and len(whole) >= _MANY
            and len(words) > 1
            and len(words[-1]) > _MANY
            and words[-1] == whole[-1]
            and len(text) < len(full)
        )

    return [
        item.model_copy(update={"doubt": item.doubt or note})
        if item.column_key in held & set(template.same_person_names)
        and (compact_text(item.text) not in best or 2 * len(item.text) < len(best))
        and (
            2 * len(item.text) < len(best)
            and compact_text(item.text) in best
            or SequenceMatcher(None, compact_text(item.text), best).ratio() >= _ALIKE
            or shorter(item.text)
        )
        else item
        for item in observations
    ]


def _streets_and_towns(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """One long word of a street or town misread, when three pages spell it alike."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    seen: dict[str, set[int]] = defaultdict(set)
    for index, texts in pages:
        for text in texts:
            if (text.model_confidence or 0.0) >= 0.85:
                for word in _WORD.findall(text.value):
                    seen[word.casefold()].add(index)
    common = {word for word, at in seen.items() if len(at) >= _MANY}

    def right(match: re.Match[str]) -> str:
        word = match[0].casefold()
        if len(seen.get(word, ())) > 1:
            return match[0]
        near = [w for w in common if edit_distance(w, word) <= len(word) // 5]
        if len(near) != 1:
            return match[0]
        return near[0].upper() if match[0].isupper() else near[0].capitalize()

    result = []
    for item in observations:
        if item.column_key in (*parts.lines[1:], parts.city):
            fixed = _WORD.sub(right, item.text)
            if fixed != item.text:
                item = item.model_copy(update={"text": fixed})
        result.append(item)
    return result


def _number_in_street(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "152 Lake Road" read unsurely, when two other pages say "132 Lake Road"."""
    parts = template.address_parts
    if parts is None:
        return list(observations)

    def split(text: str) -> tuple[str, str] | None:
        found = _NUMBER_AND_STREET.match(text)
        return (found[1], found[2].casefold()) if found else None

    seen: dict[tuple[str, str], set[int]] = defaultdict(set)
    for item in observations:
        if item.column_key in parts.lines and (item.model_confidence or 0.0) >= _SURE:
            said = split(item.text)
            if said:
                seen[said].add(item.page_index)
    result: list[FieldObservation] = []
    for item in observations:
        said = split(item.text) if item.column_key in parts.lines else None
        if said and (item.model_confidence or 0.0) < _CLEAR:
            better: dict[str, set[int]] = defaultdict(set)
            for (number, street), at in seen.items():
                if (
                    edit_distance(number, said[0]) == 1
                    and len(number) == len(said[0])
                    and edit_distance(street, said[1]) <= 2  # noqa: PLR2004
                ):
                    better[number] |= at
            if len(better) == 1 and len(next(iter(better.values()))) > 1:
                text = item.text.replace(said[0], next(iter(better)), 1)
                item = item.model_copy(update={"text": text})
        result.append(item)
    return result


def _same_home_twice(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Customer and parents live in one house: the surer box gives each part.

    Known by the same house number and a like street in both boxes of one page.
    """
    parts = template.address_parts
    if parts is None:
        return list(observations)
    keys = (*parts.lines, parts.city, parts.state, parts.pin)
    boxes: dict[tuple[int, bool], dict[str, FieldObservation]] = defaultdict(dict)
    for item in observations:
        section = item.section_id or ""
        if item.column_key not in keys or item.doubtful_page or "office" in section:
            continue
        parents = section.startswith("parent")
        if parents or re.match(r"current_resid|contact_details", section):
            box = boxes[item.page_index, parents]
            old = box.get(item.column_key)
            if old is None or (item.model_confidence or 0) > (
                old.model_confidence or 0
            ):
                box[item.column_key] = item
    result = list(observations)
    for (page, parents), box in list(boxes.items()):
        home = boxes.get((page, False))
        if not parents or home is None:
            continue
        ours, theirs = home.get(parts.lines[0]), box.get(parts.lines[0])
        if ours is None or theirs is None or not _one_door(ours.text, theirs.text):
            continue
        place = ours.section_id
        for key, other in box.items():
            mine = home.get(key)
            surer = mine is None or (mine.model_confidence or 0.0) + 0.3 <= (
                other.model_confidence or 0.0
            )
            if not surer:
                continue
            note = "THE SAME HOME IS READ MORE SURELY IN THE PARENTS' BOX"
            result = [
                i.model_copy(update={"doubt": i.doubt or note}) if i is mine else i
                for i in result
            ]
            result.append(
                other.model_copy(
                    update={
                        "section_id": place,
                        "region_id": f"{other.region_id}>home",
                    }
                )
            )
    return result


def _one_door(left: str, right: str) -> bool:
    doors = [re.search(r"\d+", text) for text in (left, right)]
    streets = [
        compact_text(re.sub(r"^.*?\d+\S*", "", text, count=1)) for text in (left, right)
    ]
    return (
        doors[0] is not None
        and doors[1] is not None
        and doors[0][0] == doors[1][0]
        and min(map(len, streets)) > _MANY
        and SequenceMatcher(None, streets[0], streets[1]).ratio() >= _ALIKE
    )


def _ration_card_shown(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "12/W/0123456 (R/C)" among the proofs a visitor was shown."""
    spec = next((f for f in template.fields if "ration_card" in f.validators), None)
    if spec is None or any(
        i.column_key == spec.key and re.search(r"\d{7}", i.text) for i in observations
    ):
        return []
    for index, texts in pages:
        beside = next(
            (i for i in observations if i.page_index == index and not i.doubtful_page),
            next(iter(observations), None),
        )
        for text in texts:
            number = _RATION_CARD.search(text.value)
            if (
                number is None
                and not text.asked_field
                and (text.model_confidence or 0.0) >= _SURE
            ):  # printed on top of the family's card, without a label
                number = _RATION_CARD_ALONE.fullmatch(text.value)
            if number is None or beside is None:
                continue
            context = ValidationContext(column_key=spec.key, document_id="same-file")
            return [
                beside.model_copy(
                    update={
                        "column_key": spec.key,
                        "region_id": f"proof:{index}:{spec.key}",
                        "page_index": index,
                        "bbox": text.value_box or text.piece,
                        "doubtful_page": False,
                        "pdf_label": text.label or "(no label)",
                        "page_type": spec.look_in[0] if spec.look_in else None,
                        "text": number[1],
                        "section_id": None,
                        "doubt": None,
                        "off_route": False,
                        "second_look": None,
                        "model_confidence": text.model_confidence,
                        "validator_results": run_validators(
                            spec.validators, number[1], context
                        ),
                    }
                )
            ]
    return []


def one_number_once(rows: Sequence[Row], template: TemplateConfig) -> list[Row]:
    """A mobile number that an earlier column of the row already has is left out."""
    keys = [f.key for f in template.fields if "indian_mobile" in f.validators]
    result: list[Row] = []
    for row in rows:
        updated, seen = dict(row), set()
        for key in keys:
            cell = updated.get(key)
            number = compact_text(cell.value or "") if cell else ""
            if cell is not None and number in seen:
                updated[key] = FieldValue(
                    column_key=key,
                    status=FieldStatus.NOT_FOUND,
                    confidence=0.0,
                    reason="THE SAME NUMBER IS ALREADY THERE",
                )
            elif number:
                seen.add(number)
        result.append(updated)
    return result
