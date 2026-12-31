"""Row planning (P8.2): how many rows a pack yields and who owns each value.

Row count and value placement follow the template's per-field ``cardinality``
(config, S1); nothing here knows any document, person or address. The planner
only *assigns*: it never chooses between conflicting values and never guesses
an owner. Anything it cannot place with certainty is returned in
``RowPlan.unassigned`` with a reason, so a later stage sends it to review
instead of writing it into the wrong person's row.

Inputs are mapping-local models so this stage does not import another stage's
internals; the pipeline adapts person detection (P3.4) and label anchoring
(P4) output into them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

from pydantic import BaseModel, ConfigDict, Field

from torus.config.schemas import Cardinality, TemplateConfig
from torus.core.errors import MappingError
from torus.core.models import BBox, SecondLook, ValidationResult
from torus.core.types import FieldStatus, FieldType
from torus.mapping.answers import edit_distance

MAIN_ADDRESS_GROUP = "main"
CARD_ADDRESS_GROUP = "page:"
_ADDRESS_WORDS = 3  # a whole address, not a stray word
_SAME_ADDRESS = 0.8
_LANDMARK_NAME = 6
_SAME_WORD = 0.65  # one handwritten word, read twice
UNASSIGNED_PASSTHROUGH = "passthrough_column"
UNASSIGNED_SHARED_PAGE = "shared_page_multi_person"
UNASSIGNED_AMBIGUOUS_ADDRESS = "ambiguous_address_group"


class PageOwner(BaseModel):
    """Which person slot a page belongs to; ``person_index=None`` means shared."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_index: int = Field(ge=0)
    person_index: int | None = Field(default=None, ge=0)
    person_role: str | None = None


class FieldObservation(BaseModel):
    """One located, voted value for a column, with its evidence region."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_key: str = Field(min_length=1)
    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    bbox: BBox
    pdf_label: str | None = None
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    status: FieldStatus = Field(
        default=FieldStatus.NEEDS_REVIEW,
        description="Consensus status (P6.4); the mapper never raises it.",
    )
    anchored: bool = Field(
        default=False,
        description="True when a label anchor located this value (P4.2).",
    )
    validator_results: list[ValidationResult] = Field(
        default_factory=list,
        description="Validator outcomes for this value (P7); empty = not validated.",
    )
    address_group: str | None = Field(
        default=None,
        description=(
            "Opaque id of the address block this value sits in, scoped to its "
            "person. Set by layout; None when the block is unknown."
        ),
    )
    localization_method: str | None = None
    section_id: str | None = None
    doubtful_page: bool = Field(
        default=False,
        description="Read from a page that holds no answers (blank, checklist, ...).",
    )
    page_type: str | None = None
    off_route: bool = Field(
        default=False,
        description="Its label was read on a page type this column does not expect.",
    )
    second_reader_agrees: bool | None = None
    in_place: bool = Field(
        default=False,
        description="The page itself shows that the answer belongs on it.",
    )
    page_quality: float | None = None
    model_confidence: float | None = None
    second_look: SecondLook | None = None
    doubt: str | None = Field(
        default=None, description="What else on the paper speaks against this answer."
    )
    written_as: str | None = Field(
        default=None,
        description="The text as read, when it was put into English letters.",
    )


class PlannedRow(BaseModel):
    """One output row: a person x address block, with the values assigned to it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    person_index: int | None
    person_role: str | None
    address_group: str | None
    values: dict[str, list[FieldObservation]] = Field(default_factory=dict)


class Unassigned(BaseModel):
    """An observation the planner could not place with certainty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation: FieldObservation
    reason: str = Field(min_length=1)


class RowPlan(BaseModel):
    """Planned rows plus everything that could not be placed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: list[PlannedRow]
    unassigned: list[Unassigned] = Field(default_factory=list)


def _reading_order(obs: FieldObservation) -> tuple[int, float, float, str, str]:
    return (obs.page_index, obs.bbox.y0, obs.bbox.x0, obs.region_id, obs.column_key)


def _plain_words(text: str | None) -> set[str]:
    return set(re.findall(r"[^\W_]+", (text or "").casefold()))


def names_place(obs: FieldObservation, words: Sequence[str]) -> bool:
    """The section heading or the printed label contains one of these words."""
    printed = _plain_words(obs.section_id) | _plain_words(obs.pdf_label)
    return any(_plain_words(word) <= printed for word in words if word.strip())


_CLEARLY_READ = 0.9  # a house number read less surely may be a misread one


def _same_place(left: str, right: str) -> bool:
    a, b = ("".join(sorted_words(t)) for t in (left, right))
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= _SAME_ADDRESS


def _one_dash(house: str) -> str:
    return house.replace("-", "/")


def _house_and_pins(texts: Sequence[str]) -> tuple[set[str], set[str]]:
    """First number of each line, and every six-digit PIN."""
    numbers = [re.findall(r"\d+(?:[/-]\d+)*", text) for text in texts]
    pins = {n for found in numbers for n in found if re.fullmatch(r"[1-9]\d{5}", n)}
    return {found[0] for found in numbers if found} - pins, pins


def _same_landmark(left: str, right: str, template: TemplateConfig) -> bool:
    """Both name a landmark ("Opp. ..."), and it is the same one."""
    parts = template.address_parts
    if parts is None or not parts.landmark_words:
        return False
    starts = "|".join(re.escape(word) for word in parts.landmark_words)

    def place(text: str) -> str:
        found = re.search(rf"\b(?:{starts})\b(.*)", text.casefold())
        return re.sub(r"[\W_]+", "", found[1].split(",")[0]) if found else ""

    a, b = place(left), place(right)
    return (
        min(len(a), len(b)) >= _LANDMARK_NAME
        and SequenceMatcher(None, a, b).ratio() >= _SAME_ADDRESS
    )


def _near_house(left: Sequence[str], right: Sequence[str]) -> bool:
    """House numbers that agree, or differ by one misread or extra character."""
    own, other = (_house_and_pins(texts)[0] for texts in (left, right))
    return any(
        edit_distance(_one_dash(a), _one_dash(b)) <= 1 for a in own for b in other
    )


def _pins_in(items: Iterable[FieldObservation]) -> set[str]:
    texts = [re.sub(r"\s", "", item.text) for item in items]
    return {text for text in texts if re.fullmatch(r"[1-9]\d{5}", text)}


def sorted_words(text: str) -> list[str]:
    return sorted(_plain_words(text))


def further_homes(template: TemplateConfig) -> list[str]:
    """Row sections that are homes too, such as the parents': they have no code."""
    return [
        word.casefold()
        for word in template.address_row_sections
        if word not in template.address_type_codes
    ]


def _headings(word: str, template: TemplateConfig) -> list[str]:
    """All headings of one place, one row: "Office" and "Employer" have one code."""
    code = template.address_type_codes.get(word)
    return [
        other
        for other in template.address_row_sections
        if other == word
        or (code is not None and template.address_type_codes.get(other) == code)
    ]


def _repeats_home(
    block: Sequence[str], homes: Sequence[str], pins: set[str], known_pins: set[str]
) -> bool:
    """The same home again, so it needs no second row.

    With one PIN and one street, a different house number is far more often a
    misread digit than a second home. Without a PIN the number has to agree too.
    """
    house, _ = _house_and_pins(block)
    known, _ = _house_and_pins(homes)
    if pins and known_pins and not any(_near(a, b) for a in pins for b in known_pins):
        return False
    same_pin = bool(pins & known_pins)
    if (
        not same_pin
        and house
        and known
        and not any(_near(a, b) for a in house for b in known)
    ):
        return False

    def letters(texts: Sequence[str]) -> set[str]:
        return {
            word
            for text in texts
            for word in _plain_words(text)
            if len(word) > 2 and word.isalpha()
        }

    own, other = letters(block), letters(homes)
    found = [
        word
        for word in own
        if any(SequenceMatcher(None, word, o).ratio() >= _SAME_WORD for o in other)
    ]
    return bool(own) and 2 * len(found) > len(own)


def _near(left: str, right: str) -> bool:
    a, b = _one_dash(left), _one_dash(right)
    return a == b or (
        len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    )


def group_address_blocks(
    owners: Sequence[PageOwner],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> list[FieldObservation]:
    """Give each clearly read further address of a person its own row.

    Two kinds, both named by the template: a block under a configured heading
    (an office), and the address on a page of a configured type (an identity
    card) when it differs from the addresses already placed. A block counts as
    clearly read when two or more columns with different printed labels were read
    in one section of one page, or, on such a card, a whole address line was. Everything
    less certain stays on the person's main row, exactly as without this step.
    """
    person_of = {owner.page_index: owner.person_index for owner in owners}
    specs = {
        spec.key: spec
        for spec in template.scored_fields()
        if spec.cardinality is Cardinality.PER_ADDRESS and spec.derived is None
    }
    movable = [
        (index, obs)
        for index, obs in enumerate(observations)
        if obs.column_key in specs
        and obs.address_group is None
        and not obs.doubtful_page
    ]

    def is_address(obs: FieldObservation) -> bool:
        return specs[obs.column_key].type is FieldType.ADDRESS

    parts = template.address_parts
    landmarks = [_plain_words(x) for x in parts.landmark_labels] if parts else []

    def beside(obs: FieldObservation) -> bool:
        return _plain_words(obs.pdf_label) in landmarks

    same_home: set[int] = set()
    group_of: dict[int, str] = {}
    homes = further_homes(template)
    says_same = [_plain_words(text) for text in template.same_address_words]
    for word in template.address_row_sections:
        headings = _headings(word, template)
        if headings[0] != word:
            continue  # done together with the first one
        named = [
            (index, obs)
            for index, obs in movable
            if index not in group_of
            and names_place(obs, headings)
            # A card's address is compared as a whole further below.
            and not (
                word.casefold() in homes
                and obs.page_type in template.address_row_page_types
            )
            and not _plain_words(obs.pdf_label)
            & {w.casefold() for w in template.main_address_words}
        ]
        for person in {person_of.get(obs.page_index) for _, obs in named}:
            mine = [(i, o) for i, o in named if person_of.get(o.page_index) == person]
            if word.casefold() in homes:
                own = [o.text for _, o in mine if is_address(o) and not beside(o)]
                mine_ids = {i for i, _ in mine}
                main = [
                    o
                    for i, o in movable
                    if i not in mine_ids
                    and i not in group_of
                    and person_of.get(o.page_index) == person
                    and o.page_type not in template.address_row_page_types
                ]
                if any(w <= _plain_words(t) for w in says_same for t in own if w):
                    continue
                if _repeats_home(
                    own,
                    [o.text for o in main if is_address(o) and not beside(o)],
                    _pins_in(o for _, o in mine if not is_address(o)),
                    _pins_in(o for o in main if not is_address(o)),
                ):
                    # One home written twice: its landmark counts for both.
                    same_home.update(i for i, o in mine if beside(o))
                    continue
            blocks: dict[tuple[int, str], list[FieldObservation]] = {}
            for _, obs in mine:
                key = (obs.page_index, obs.section_id or "")
                blocks.setdefault(key, []).append(obs)
            if any(
                len({(o.pdf_label or "").casefold() for o in block}) >= 2
                and len({o.column_key for o in block}) >= 2
                and any(is_address(o) for o in block)
                for block in blocks.values()
            ):
                # The place is real: its phone and PIN on other pages belong too.
                group_of.update((i, word.casefold()) for i, _ in mine)

    cards: dict[tuple[int | None, int], list[int]] = {}
    for index, obs in movable:
        if index not in group_of and obs.page_type in template.address_row_page_types:
            key_ = (person_of.get(obs.page_index), obs.page_index)
            cards.setdefault(key_, []).append(index)
    placed: dict[int | None, list[str]] = {}
    pins_of: dict[int | None, set[str]] = {}
    for index, obs in movable:
        on_card = obs.page_type in template.address_row_page_types
        if index in group_of or on_card:
            continue
        person = person_of.get(obs.page_index)
        if is_address(obs):
            placed.setdefault(person, []).append(obs.text)
        if specs[obs.column_key].type is FieldType.PIN:
            pins_of.setdefault(person, set()).add(re.sub(r"\D", "", obs.text))
    for (person, page), indexes in cards.items():
        lines = list(
            dict.fromkeys(
                observations[i].text for i in indexes if is_address(observations[i])
            )
        )
        known = placed.setdefault(person, [])
        whole = [t for t in lines if len(sorted_words(t)) >= _ADDRESS_WORDS]
        if not whole and len({observations[i].column_key for i in indexes}) < 2:
            continue
        clear_houses, _ = _house_and_pins(
            [
                observations[i].text
                for i in indexes
                if is_address(observations[i])
                and (observations[i].model_confidence or 0.0) >= _CLEARLY_READ
                and observations[i].second_look not in ("changed", "doubted")
            ]
        )
        main_houses, _ = _house_and_pins(known)
        # Two homes in one street share its name, not the house number.
        other_house = (
            template.asked
            and bool(clear_houses and main_houses)
            and not {_one_dash(h) for h in clear_houses}
            & {_one_dash(h) for h in main_houses}
        )
        if any(
            _same_landmark(line, k, template) and _near_house(lines, known)
            for line in lines
            for k in known
        ):
            continue
        if not lines or (
            not other_house
            and any(_same_place(line, k) for line in lines for k in known)
        ):
            continue
        # Same house number and PIN: the same home, however the street was read.
        pin_texts = [
            observations[i].text
            for i in indexes
            if specs[observations[i].column_key].type is FieldType.PIN
        ]
        houses, pins = _house_and_pins([*lines, *pin_texts])
        known_houses, known_pins = _house_and_pins(known)
        known_pins |= pins_of.get(person, set())
        if houses & known_houses and pins & known_pins:
            continue
        known.extend(lines)
        pins_of.setdefault(person, set()).update(pins)
        group_of.update(dict.fromkeys(indexes, f"{CARD_ADDRESS_GROUP}{page:05d}"))

    # A person always has a main row: with no other address, the first group is it.
    people_with_main = {
        person_of.get(obs.page_index)
        for i, obs in movable
        if i not in group_of and is_address(obs)
    }
    first_group: dict[int | None, str] = {}
    for index in sorted(group_of, key=lambda i: _group_rank(group_of[i], homes)):
        person = person_of.get(observations[index].page_index)
        if person not in people_with_main:
            first_group.setdefault(person, group_of[index])
    for index, name in list(group_of.items()):
        person = person_of.get(observations[index].page_index)
        if first_group.get(person) == name:
            del group_of[index]
    split_people = {person_of.get(observations[i].page_index) for i in group_of}
    result: list[FieldObservation] = []
    for index, obs in enumerate(observations):
        if (
            obs.column_key in specs
            and obs.address_group is None
            and person_of.get(obs.page_index) in split_people
        ):
            obs = obs.model_copy(
                update={"address_group": group_of.get(index, MAIN_ADDRESS_GROUP)}
            )
        if index in same_home:
            obs = obs.model_copy(update={"section_id": None})
        result.append(obs)
    return result


def _group_rank(name: str, homes: Sequence[str]) -> tuple[int, str]:
    """Row order of a person: main address, other homes, cards by page, the rest."""
    if name == MAIN_ADDRESS_GROUP:
        return (0, "")
    if name in homes:
        return (1, name)
    if name.startswith(CARD_ADDRESS_GROUP):
        return (2, name)
    return (3, "")


def plan_rows(
    owners: Sequence[PageOwner],
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
) -> RowPlan:
    """Decide the rows of a pack and assign each observation to them."""
    owner_by_page: dict[int, PageOwner] = {}
    for owner in owners:
        if owner.page_index in owner_by_page:
            raise MappingError(f"page {owner.page_index} has more than one owner")
        owner_by_page[owner.page_index] = owner

    person_roles: dict[int, str | None] = {}
    for owner in sorted(owner_by_page.values(), key=lambda o: o.page_index):
        if owner.person_index is None:
            continue
        if person_roles.get(owner.person_index) is None:
            person_roles[owner.person_index] = owner.person_role
    persons: list[int | None] = [*sorted(person_roles)] if person_roles else [None]

    ordered = sorted(observations, key=_reading_order)

    # Pass 1: classify each observation to a target person (or unassigned).
    unassigned: list[Unassigned] = []
    pack_obs: list[FieldObservation] = []
    person_obs: dict[int | None, list[FieldObservation]] = {p: [] for p in persons}
    address_obs: dict[int | None, list[FieldObservation]] = {p: [] for p in persons}
    groups: dict[int | None, list[str]] = {p: [] for p in persons}

    for obs in ordered:
        spec = template.field(obs.column_key)
        if spec is None:
            raise MappingError(f"column {obs.column_key!r} is not in the template")
        if obs.page_index not in owner_by_page:
            raise MappingError(
                f"observation for {obs.column_key!r} is on page {obs.page_index}, "
                "which has no owner entry"
            )
        if spec.passthrough:
            unassigned.append(
                Unassigned(observation=obs, reason=UNASSIGNED_PASSTHROUGH)
            )
            continue
        if spec.cardinality is Cardinality.PER_PACK:
            pack_obs.append(obs)
            continue

        person = owner_by_page[obs.page_index].person_index
        if person is None:
            if len(persons) != 1:
                unassigned.append(
                    Unassigned(observation=obs, reason=UNASSIGNED_SHARED_PAGE)
                )
                continue
            # A single-person (or person-less) pack has only one possible owner.
            person = persons[0]

        if spec.cardinality is Cardinality.PER_PERSON:
            person_obs[person].append(obs)
            continue

        address_obs[person].append(obs)
        if obs.address_group is not None and obs.address_group not in groups[person]:
            groups[person].append(obs.address_group)

    # The phone written in the block of a further home belongs to that home's row.
    beside_home: dict[tuple[int | None, str], list[FieldObservation]] = {}
    for person in persons:
        homes = [g for g in further_homes(template) if g in groups[person]]
        for obs in list(person_obs[person]):
            spec = template.field(obs.column_key)
            home = next(
                (g for g in homes if g in (obs.section_id or "").split("_")), None
            )
            if home and spec is not None and spec.type is FieldType.PHONE_IN:
                person_obs[person].remove(obs)
                beside_home.setdefault((person, home), []).append(obs)

    # Pass 2: build rows, one per (person, address group).
    rows: list[PlannedRow] = []
    for person in persons:
        # Main address first (stable): it is the row that carries person values.
        ordered_groups = sorted(
            groups[person], key=lambda g: _group_rank(g, further_homes(template))
        )
        person_groups: list[str | None] = [*ordered_groups] or [None]
        for group_index, group in enumerate(person_groups):
            values: dict[str, list[FieldObservation]] = {}
            if group_index == 0:
                for obs in pack_obs + person_obs[person]:
                    values.setdefault(obs.column_key, []).append(obs)
            for obs in beside_home.get((person, group or ""), []):
                values.setdefault(obs.column_key, []).append(obs)
            for obs in address_obs[person]:
                if obs.address_group is None and group is not None:
                    continue
                if obs.address_group != group:
                    continue
                values.setdefault(obs.column_key, []).append(obs)
            rows.append(
                PlannedRow(
                    person_index=person,
                    person_role=person_roles.get(person)
                    if person is not None
                    else None,
                    address_group=group,
                    values={
                        k: sorted(v, key=_reading_order) for k, v in values.items()
                    },
                )
            )
        # Address values with no group cannot be tied to one of several blocks.
        if groups[person]:
            for obs in address_obs[person]:
                if obs.address_group is None:
                    unassigned.append(
                        Unassigned(observation=obs, reason=UNASSIGNED_AMBIGUOUS_ADDRESS)
                    )

    unassigned.sort(key=lambda u: _reading_order(u.observation))
    return RowPlan(rows=rows, unassigned=unassigned)
