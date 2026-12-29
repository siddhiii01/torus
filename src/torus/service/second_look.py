"""Which answers deserve a second reading, and what its result changes.

Runs once after all pages are read, so a value can also be doubted because another
page says something slightly different. Every first reading is kept: the second one
is added beside it, and the rules that fill the columns choose between the two.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from PIL import Image

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import (
    TRANSCRIPTION_METHOD,
    BBox,
    FieldLocalization,
    TranscribedText,
    ValidationContext,
)
from torus.mapping.answers import (
    NOT_APPLICABLE,
    edit_distance,
    same_but_misread,
    words,
)
from torus.output.page_images import Word, WordFinder, label_places
from torus.readers.general_vlm.second_look import (
    EMPTY,
    READ,
    UNCLEAR,
    Question,
    SecondAnswer,
    pictures,
    rule_for,
)
from torus.readers.general_vlm.transcription import (
    carry_sections,
    compact_text,
    drop_cut_answers,
    fields_for_label,
    fields_for_text,
    section_key,
)
from torus.service.consistency import title_against, titles_by_section
from torus.service.placing import place_texts
from torus.service.readings import SavedPage, fields_for_page
from torus.validate.registry import run_validators

CHECK_FAILED = "check failed"
UNSURE = "model unsure"
DIFFERS = "read differently elsewhere"
NOTHING_READ = "label without an answer"
TITLE_DIFFERS = "does not fit the title"

# A second reading further away than this is about another row, not this answer.
_OTHER_ROW_SHARE = 0.4
_OTHER_ROW_MIN = 2
_GUESS = 0.5  # below this the model itself thinks another text is as likely
_ROW = 0.008  # answers of one row differ this much in height on the page
_LETTER_MAX = 0.02  # share of the page width one printed letter can take
_FEW_ROWS = 0.08
_ONE_COLUMN = 0.3

Ask = Callable[[int, Sequence[Question]], Sequence[SecondAnswer]]


@dataclass
class _Item:
    """An answer as the matching step sees it."""

    page: int
    position: int  # in SavedPage.texts
    text: TranscribedText  # with its section heading carried over
    fields: list[FieldSpec]
    reasons: set[str] = field(default_factory=set)

    @property
    def value(self) -> str:
        return compact_text(self.text.value)


@dataclass
class _Doubt:
    """One place on a page to read again; overlapping strips can give it twice."""

    items: list[_Item]
    text: TranscribedText
    fields: list[FieldSpec]
    reasons: set[str]


def passes(text: str, fields: Sequence[FieldSpec], page_type: str | None) -> bool:
    """Whether at least one of the columns accepts the text."""
    return any(
        all(
            result.passed
            for result in run_validators(
                spec.validators,
                text,
                ValidationContext(
                    column_key=spec.key, page_types=(page_type,) if page_type else ()
                ),
            )
        )
        for spec in fields
    )


def find_doubts(
    pages: Sequence[SavedPage], template: TemplateConfig, *, below: float
) -> dict[int, list[_Doubt]]:
    """Places to read again, by page index."""
    ignored = {words(text) for text in (*template.never_answers, *NOT_APPLICABLE)}
    usable = [p for p in pages if not (p.doubtful or p.unread or p.skipped)]
    items = [
        item
        for page in usable
        for item in _items(page, template)
        if words(item.text.value) not in ignored
    ]
    types = {page.index: page.page_type for page in usable}
    titles = {page.index: titles_by_section(page.texts, template) for page in usable}
    for item in items:
        if any(
            title_against(
                spec,
                item.text.value,
                section_key(item.text.section),
                titles[item.page],
                template,
            )
            for spec in item.fields
        ):
            item.reasons.add(TITLE_DIFFERS)
        if not passes(item.text.value, item.fields, types[item.page]):
            item.reasons.add(CHECK_FAILED)
        if (
            item.text.model_confidence is not None
            and item.text.model_confidence < below
        ):
            item.reasons.add(UNSURE)
        keys = {spec.key for spec in item.fields}
        if any(
            other.value != item.value
            and keys & {spec.key for spec in other.fields}
            and same_but_misread(item.value, other.value)
            for other in items
        ):
            item.reasons.add(DIFFERS)
    found: dict[int, list[_Doubt]] = {}
    for page in usable:
        own = [item for item in items if item.page == page.index]
        doubts = [
            _Doubt(
                items=group,
                text=group[0].text,
                fields=group[0].fields,
                reasons=set().union(*(item.reasons for item in group)),
            )
            for group in _places(own)
            if any(item.reasons for item in group)
            and all(item.text.second_look is None for item in group)
        ]
        have = {spec.key for item in own for spec in item.fields}
        routed = fields_for_page(template, page.page_type, page.also_types)
        for blank in page.empty:
            fields = fields_for_label(blank.label, routed)
            if fields and not have & {spec.key for spec in fields}:
                have |= {spec.key for spec in fields}  # a repeated label: ask once
                doubts.append(_Doubt([], blank, fields, {NOTHING_READ}))
        if doubts:
            found[page.index] = doubts
    return found


def _items(page: SavedPage, template: TemplateConfig) -> list[_Item]:
    routed = fields_for_page(template, page.page_type, page.also_types)
    # carry_sections() returns the answers grouped by piece: same order here.
    pieces = list(dict.fromkeys(_corners(text.piece) for text in page.texts))
    order = sorted(
        range(len(page.texts)),
        key=lambda i: pieces.index(_corners(page.texts[i].piece)),
    )
    carried = carry_sections(page.texts)
    whole = {id(text) for text in drop_cut_answers(carried)}
    return [
        _Item(page.index, position, text, fields)
        for position, text in zip(order, carried, strict=True)
        if id(text) in whole and (fields := fields_for_text(text, routed))
    ]


def _corners(box: BBox) -> tuple[float, float, float, float]:
    return (box.x0, box.y0, box.x1, box.y1)


def _places(items: Sequence[_Item]) -> list[list[_Item]]:
    """Answers grouped by the place they were read from."""
    groups: list[list[_Item]] = []
    for item in items:
        for group in groups:
            if all(_same_row(item, other) for other in group):
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def _same_row(left: _Item, right: _Item) -> bool:
    """The same row seen in two overlapping strips, not two rows of one strip."""
    a, b = left.text, right.text
    sections = {section_key(a.section), section_key(b.section)} - {"unknown"}
    return (
        a.piece != b.piece
        and a.piece.y0 < b.piece.y1
        and b.piece.y0 < a.piece.y1
        and words(a.label) == words(b.label)
        and len(sections) < 2
        and (left.value == right.value or same_but_misread(left.value, right.value))
    )


def _labels(text: TranscribedText, on_page: Sequence[Word]) -> list[BBox]:
    """Every place in its strip where this answer's label may be printed."""
    if not text.label.strip():
        return []
    piece = text.piece
    inside = [
        word
        for word in on_page
        if piece.y0 <= (word[1].y0 + word[1].y1) / 2 <= piece.y1
    ]
    item = FieldLocalization(
        field_key="text",
        field_label=text.label,
        section_id=section_key(text.section),
        page_index=0,
        label_bbox=piece,
        value_bbox=piece,
        method=TRANSCRIPTION_METHOD,
    )
    # Words of two columns can spell a label together; no print is that wide.
    widest = _LETTER_MAX * (len(text.label) + 1)
    return [box for box in label_places(item, inside) if box.x1 - box.x0 <= widest]


def find_labels(
    texts: Sequence[TranscribedText], on_page: Sequence[Word]
) -> dict[int, BBox]:
    """The label of each answer, by position, where only one place is possible.

    Forms print the same label for home, office and a second applicant. Answers are
    listed from top to bottom, so the answers before and after one, whose places are
    known, leave only some of those places. A few neighbouring rows are given as one
    box; places further apart stay unknown, never guessed.
    """
    places = {i: _labels(text, on_page) for i, text in enumerate(texts)}
    found: dict[int, BBox] = {}
    for piece in {_corners(text.piece): text.piece for text in texts}.values():
        own = [i for i, text in enumerate(texts) if text.piece == piece]
        rows = _downwards(
            [
                (i, (texts[i].value_box or places[i][0]).y0)
                for i in own
                if texts[i].value_box is not None or len(places[i]) == 1
            ]
        )
        for i in own:
            above = max((y for j, y in rows if j < i), default=piece.y0)
            below = min((y for j, y in rows if j > i), default=piece.y1)
            possible = places[i]
            if len(possible) > 1:
                possible = [b for b in possible if above - _ROW <= b.y0 <= below + _ROW]
            if not possible:
                continue
            box = BBox(
                x0=min(b.x0 for b in possible),
                y0=min(b.y0 for b in possible),
                x1=max(b.x1 for b in possible),
                y1=max(b.y1 for b in possible),
            )
            if len(possible) == 1 or (
                box.y1 - box.y0 <= _FEW_ROWS and box.x1 - box.x0 <= _ONE_COLUMN
            ):
                found[i] = box
    return found


def _downwards(rows: Sequence[tuple[int, float]]) -> list[tuple[int, float]]:
    """The longest run of answers that goes down the page; the rest mislead."""
    best: list[list[tuple[int, float]]] = []
    for row in rows:
        before = [run for run in best if run[-1][1] <= row[1] + _ROW]
        best.append([*max(before, key=len, default=[]), row])
    return max(best, key=len, default=[])


def make_question(
    doubt: _Doubt, on_page: Sequence[Word], labels: Mapping[int, BBox]
) -> Question:
    text = doubt.text
    if doubt.items:
        known = [labels[i.position] for i in doubt.items if i.position in labels]
        label = known[0] if known else None
    else:
        only = _labels(text, on_page)
        label = only[0] if len(only) == 1 else None
    value = next((i.text.value_box for i in doubt.items if i.text.value_box), None)
    band, close, located = pictures(label, value, text.piece)
    return Question(
        label=text.label,
        section=text.section,
        rule=rule_for(doubt.fields),
        band=band,
        close=close,
        located=located,
    )


def _was_a_guess(doubt: _Doubt) -> bool:
    return CHECK_FAILED in doubt.reasons or any(
        item.text.model_confidence is not None and item.text.model_confidence < _GUESS
        for item in doubt.items
    )


def _about_same_answer(first: str, second: str) -> bool:
    longest = max(len(first), len(second))
    return (
        first in second
        or second in first
        or edit_distance(first, second)
        <= max(_OTHER_ROW_MIN, _OTHER_ROW_SHARE * longest)
    )


def apply_answer(
    page: SavedPage,
    doubt: _Doubt,
    question: Question,
    answer: SecondAnswer,
    *,
    below: float,
    on_page: Sequence[Word] = (),
) -> tuple[SavedPage, str]:
    """The page with the second reading recorded, and what came of it."""
    texts = list(page.texts)

    def mark(item: _Item, state: str, confidence: float | None = None) -> None:
        old = texts[item.position]
        update: dict[str, object] = {"second_look": state}
        if confidence is not None:
            update["model_confidence"] = max(confidence, old.model_confidence or 0.0)
        texts[item.position] = old.model_copy(update=update)

    def added(value: str) -> None:
        new = TranscribedText(
            section=doubt.text.section,
            label=doubt.text.label,
            value=value,
            piece=question.band if question.located else doubt.text.piece,
            model_confidence=answer.confidence,
            second_look="changed",
        )
        texts.extend(place_texts([new], on_page))

    second = compact_text(answer.value)
    if not doubt.items:
        # Nothing was read the first time: only a sound, sure answer may fill it.
        if (
            answer.outcome != READ
            or not question.located
            or (answer.confidence or 0.0) < below
            or not passes(answer.value, doubt.fields, page.page_type)
        ):
            return page, "still empty"
        added(answer.value)
        return page.model_copy(update={"texts": texts}), "filled"
    if answer.outcome in (UNCLEAR, EMPTY):
        for item in doubt.items:
            mark(item, "unclear")
        return page.model_copy(update={"texts": texts}), "unclear"
    if answer.outcome != READ:
        return page, "not answered"
    if not any(_about_same_answer(item.value, second) for item in doubt.items) and not (
        # A first reading that was a guess is no measure for the second one.
        question.located
        and _was_a_guess(doubt)
        and (answer.confidence or 0.0) >= below
        and passes(answer.value, doubt.fields, page.page_type)
    ):
        aside = TranscribedText(
            section=doubt.text.section,
            label=doubt.text.label,
            value=answer.value,
            piece=question.band,
            model_confidence=answer.confidence,
        )
        return page.model_copy(
            update={"set_aside": [*page.set_aside, aside]}
        ), "another row"
    agreed = False
    for item in doubt.items:
        same = item.value == second
        agreed = agreed or same
        mark(item, "same" if same else "doubted", answer.confidence if same else None)
    if not agreed:
        added(answer.value)
    outcome = "same" if agreed else "changed"
    return page.model_copy(update={"texts": texts}), outcome


def look_twice(
    pages: Mapping[int, SavedPage],
    images: Mapping[int, Image.Image],
    template: TemplateConfig,
    ask: Ask,
    *,
    below: float,
    find_words: WordFinder | None = None,
    say: Callable[[str], None] = lambda message: None,
    on_page: Callable[[SavedPage], None] = lambda page: None,
) -> dict[int, SavedPage]:
    """Read every doubtful answer once more; returns the pages that changed."""
    doubts = find_doubts(list(pages.values()), template, below=below)
    changed: dict[int, SavedPage] = {}
    reasons = Counter(r for group in doubts.values() for d in group for r in d.reasons)
    say(
        f"second look: {sum(map(len, doubts.values()))} answer(s) on "
        f"{len(doubts)} page(s)"
        + "".join(f"; {name}: {count}" for name, count in sorted(reasons.items()))
    )
    for index, group in doubts.items():
        if index not in images:
            continue
        try:
            on_paper = find_words(images[index]) if find_words is not None else []
        except Exception as exc:  # noqa: BLE001 - only helps to point at the place
            say(f"page {index + 1}: word finder FAILED ({type(exc).__name__})")
            on_paper = []
        labels = find_labels(pages[index].texts, on_paper)
        questions = [make_question(doubt, on_paper, labels) for doubt in group]
        # An empty label whose place is unknown gives nothing closer to look at.
        pairs = [
            (doubt, question)
            for doubt, question in zip(group, questions, strict=True)
            if doubt.items or question.located
        ]
        if not pairs:
            continue
        answers = ask(index, [question for _, question in pairs])
        page = pages[index]
        outcomes: Counter[str] = Counter()
        for (doubt, question), answer in zip(pairs, answers, strict=True):
            page, outcome = apply_answer(
                page, doubt, question, answer, below=below, on_page=on_paper
            )
            outcomes[outcome] += 1
        page = page.model_copy(update={"requests": page.requests + len(pairs)})
        changed[index] = page
        on_page(page)
        say(
            f"page {index + 1}: second look at {len(pairs)} answer(s), "
            f"{sum(q.located for _, q in pairs)} with a known place: "
            + ", ".join(f"{count} {name}" for name, count in outcomes.most_common())
        )
    return changed
