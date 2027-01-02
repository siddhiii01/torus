"""Values that belong to the bank, to another paper or to another column.

A file also shows the phone of the branch, the licence of a stamp vendor, the margin
of the loan and the date of an agreement. Each rule looks only at the heading, the
kind of page and what the other pages say; only with --ask-fields.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date

from torus.config.schemas import FieldSpec, TemplateConfig
from torus.core.models import TranscribedText, ValidationContext
from torus.core.types import FieldType
from torus.mapping.answers import edit_distance
from torus.mapping.llm_mapper import is_secondary
from torus.mapping.rows import FieldObservation
from torus.readers.general_vlm.transcription import compact_text
from torus.service.whose import customer_names, same_person
from torus.validate.format import date_parts, parse_date
from torus.validate.registry import run_validators

Pages = Sequence[tuple[int, Sequence[TranscribedText]]]

_SURE = 0.95
_CLEAR = 0.8
_MANY = 3
_SHORTEST_WORK = 3
_NAME_IN_EMAIL = 5
_SHORTEST_PHONE = 8
_SHORTEST_ACCOUNT = 9
_LETTERS = frozenset({"sanction_letter", "approval_memo", "other"})
_LOAN_PAPERS = frozenset({"promissory_note", "loan_agreement", "sanction_letter"})
_LICENCE = re.compile(r"driv|\bd\W?l\b|licen[cs]e", re.IGNORECASE)
_TELEPHONE = re.compile(r"\bstd\b|tel|phone|landline|mobile|\bph\b", re.IGNORECASE)
_MARGIN = re.compile(r"\bmargin\b|against the securit", re.IGNORECASE)
_NOT_BIRTH = re.compile(r"agreement|hypothecation|guarantee", re.IGNORECASE)
_BIRTHPLACE = re.compile(r"place of birth", re.IGNORECASE)
_PAPERS = re.compile(r"qualification|documents? submitted", re.IGNORECASE)
_RATE_WORDS = re.compile(r"\brate of interest\b", re.IGNORECASE)
_TITLE = re.compile(r"\s*(?:mr|mrs|ms|smt|shri|thiru|selvi)\b\.?\s*(?=[a-z])", re.I)
_ACCOUNT_BOX = re.compile(r"\b(?:account|a/?c|sb)\b", re.IGNORECASE)
_FORMS = frozenset({"application_form", "form_continuation"})
_SHORT_ACCOUNT = 4
_ADD_ON = re.compile(r"\badd\W?on\b", re.IGNORECASE)
_RELIGION = re.compile(r"\b(?:religion|caste|community)\b", re.IGNORECASE)
_LOAN_LABEL = re.compile(
    r"\W*(?:ln|loan|[as]\W?[mg]?\W?t\W?p?\W?l|spl)\W*(?:no|number)?\W*", re.IGNORECASE
)
_FIELD_TABLE = re.compile(
    r"\b(?:acreage|acres?|extent|yield|crops?|cropping|season|limit required)\b"
    r"|loan requirement|\brabi\b|\bkharif\b",
    re.IGNORECASE,
)
_ASSETS = re.compile(
    r"\b(?:assets?|propert(?:y|ies)|value|income|amount)\b", re.IGNORECASE
)
_ACTIVITY = re.compile(r"\W*(?:\d\W*)?(?:proposed )?line of activity\b", re.IGNORECASE)
_PIN_LABEL = re.compile(r"\W*pin(?:\W*code)?\W*(?:no)?\W*", re.IGNORECASE)
_STREET = re.compile(r"\b(?:street|st|lane|road|nagar)\b", re.IGNORECASE)
_SANCTION = re.compile(r"sanction\s+(?:letter|ticket|advice)", re.IGNORECASE)
_GENDER = re.compile(r"\b((?:fe)?male)\b", re.IGNORECASE)
_LOAN_NUMBER = 8
_SHORT_TOWN = 3
_MONTHS = [
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]
_MADE_UP = re.compile(r"1234567890|0{8,}")
_AREA_CODE = re.compile(r"\s*\(0\d{2,4}\)")
_WARD = re.compile(r"\W*(?:ward\b|\d+\s+road\b)", re.IGNORECASE)
_AMOUNT = re.compile(r"\W*(?:rs\.?\s*)?[\d.,]+\s*/-", re.IGNORECASE)
_CREDIT_BUREAU = re.compile(r"cibil|transunion|experian|equifax", re.IGNORECASE)
_SEX = re.compile(r"(?:sex|gender)\W*", re.IGNORECASE)
_BORN = re.compile(r"date of birth\b", re.IGNORECASE)
_FULL_DATE = re.compile(r"\W*(\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2}))\b")
_BANK_MAIL = re.compile(r"@[\w.\-]*bank", re.IGNORECASE)
_YEARS = re.compile(r"\D*(?:19|20)\d\d\s*[-–/]\s*(?:19|20)\d\d\D*")
_HOUSE = re.compile(r"\W*(?:(?:door|house|h|d|plot)?\W*no\W*)?(\d[\d/\-]*)(?!\w)", re.I)


def _heading(item: FieldObservation) -> str:
    return f"{item.section_id or ''} {item.pdf_label or ''}".replace("_", " ")


def belonging(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str = "",
) -> list[FieldObservation]:
    """Before the values are chosen, so that a right one can take the place."""
    parts = template.address_parts
    lines = set(parts.lines) if parts else set()
    city = parts.city if parts else None
    bank = _numbers_of_the_bank(pages, observations)
    homes = {
        (i.page_index, i.section_id) for i in observations if i.column_key in lines
    }

    def elsewhere(item: FieldObservation) -> bool:
        spec = template.field(item.column_key)
        if spec is None:
            return False
        heading, checks = _heading(item), set(spec.validators)
        if spec.type is FieldType.PIN:
            own = compact_text(item.text)
            label = compact_text(item.pdf_label or "")
            return (
                _ASSETS.search(heading) is not None
                or (item.page_type == "invoice" and own in label)
                or (
                    item.page_type != "id_card"
                    and own == label
                    and (
                        item.page_type == "bank_statement"
                        or (item.page_index, item.section_id) not in homes
                    )
                    and not any(
                        own in compact_text(t.value)
                        for index, texts in pages
                        if index != item.page_index
                        for t in texts
                    )
                )
            )
        if spec.key == city and _STREET.search(item.text):
            return _town_after_street(item.text) is None
        if spec.type is not FieldType.ACCOUNT and _MADE_UP.fullmatch(item.text.strip()):
            return True
        if "indian_mobile" in checks and _AREA_CODE.match(item.text):
            return True
        if checks & {"indian_mobile", "indian_landline"}:
            return re.sub(r"\D", "", item.text) in bank
        if "cin" in checks and _CREDIT_BUREAU.search(heading):
            return True
        if "email" in checks:
            return _BANK_MAIL.search(item.text) is not None
        if item.column_key == "sanction_date":
            return item.page_type == "invoice"  # the date of a bill
        if "driving_licence" in checks:
            return item.page_type in _LOAN_PAPERS and not _LICENCE.search(heading)
        if "std_code" in checks:
            return not _TELEPHONE.search(heading)
        if "interest_rate" in checks:
            return _MARGIN.search(heading) is not None
        if "ration_card" in checks:
            digits = sum(ch.isdigit() for ch in item.text)
            return digits < _MANY + 1 or _YEARS.fullmatch(item.text) is not None
        if spec.youngest:
            return _NOT_BIRTH.search(heading) is not None
        if spec.key in lines:
            return bool(_BIRTHPLACE.search(heading) or _FIELD_TABLE.search(heading))
        if spec.prefer_fuller:
            short = len(compact_text(item.text)) < _SHORTEST_WORK
            return (
                item.page_type == "invoice"
                or short
                or _RELIGION.search(heading) is not None
            )
        if "short_text" in checks:
            return (
                _PAPERS.search(heading) is not None
                or _RATE_WORDS.search(item.text) is not None
                or _AMOUNT.match(item.text) is not None
                or item.text.count("/") > 1  # printed choices
            )
        return False

    kept = [_plainly(i, template) for i in observations if not elsewhere(i)]
    kept = _account_read_surer(pages, kept, template)
    kept = _labelled_account(pages, kept, template)
    kept = _line_without_town(kept, template)
    kept = _of_this_loan(pages, kept, template, file_stem)
    kept = _short_accounts_in_the_box(kept, template)
    kept = _gender_on_most_pages(kept, template)
    kept = _email_with_the_name(pages, kept, template)
    kept = _name_of_most_pages(_without_title(kept, template), template)
    kept = _fuller_work(kept, template)
    kept = [*kept, *_stated(pages, kept, template)]
    kept = [*kept, *_listed_sanction(kept, template)]
    kept = [*kept, *_boxed_account(pages, kept, template)]
    kept = _line_of_activity(pages, kept, template)
    return _home_with_its_door(kept, template)


def _plainly(item: FieldObservation, template: TemplateConfig) -> FieldObservation:
    """ "Male / ..." is the word alone; "A B Street, Sampletown" holds the town last."""
    parts = template.address_parts
    text = item.text
    if item.column_key == "gender":
        words = {w.lower() for w in _GENDER.findall(text)}
        text = words.pop().capitalize() if len(words) == 1 else text
    elif parts and item.column_key == parts.city and _STREET.search(text):
        text = _town_after_street(text) or text
    return item if text == item.text else item.model_copy(update={"text": text})


def _town_after_street(text: str) -> str | None:
    """ "A B Street, Sampletown": one plain word after the last comma."""
    last = text.rpartition(",")[2].strip(" .")
    plain = "," in text and re.fullmatch(r"[A-Za-z]{4,}", last)
    return last if plain and not _STREET.search(last) else None


def _labelled_account(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A number that is its own label, against one in a printed account box."""
    accounts = {f.key for f in template.fields if f.type is FieldType.ACCOUNT}
    told = [i for i in observations if i.column_key in accounts]
    loans = {id(i) for i in told if _LOAN_LABEL.fullmatch(i.pdf_label or "")}
    boxed = [
        _CLEAR
        if sum(any(i.text.strip() in t.value for t in ts) for _, ts in pages) >= _MANY
        else i.model_confidence or 0.0
        for i in told
        if id(i) not in loans
        and _ACCOUNT_BOX.search(i.pdf_label or "")
        and not i.doubtful_page
    ]
    best = max(boxed, default=0.0)
    wrong = loans if best >= _CLEAR else set()
    if best >= _SURE:
        wrong = wrong | {
            id(i)
            for i in told
            if compact_text(i.pdf_label or "").isdigit()
            and not _ACCOUNT_BOX.search(i.section_id or "")
        }
    return [i for i in observations if id(i) not in wrong]


def _short_for(text: str, town: str) -> bool:
    """ "CBE" is Coimbatore: three letters of it, in order, with its first."""
    if len(text) != _SHORT_TOWN or not town.startswith(text[0]):
        return False
    letters = iter(town)
    return all(letter in letters for letter in text)


def _day(text: str) -> str | None:
    """ "20 OCT 2008" of a stamp, with its month as a number."""
    stamp = re.fullmatch(
        r"\W*(\d{1,2})\W*([A-Za-z]{3})[a-z]*\W*((?:19|20)\d\d)\W*", text
    )
    if stamp and stamp[2].lower() in _MONTHS:
        month = _MONTHS.index(stamp[2].lower()) + 1
        return f"{int(stamp[1]):02d}/{month:02d}/{stamp[3]}"
    return text.strip() if isinstance(parse_date(text), date) else None


def _line_without_town(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "A B Street, Sampletown" when Sampletown is already the town of that page."""
    parts = template.address_parts
    if parts is None:
        return list(observations)
    towns = {
        (i.page_index, compact_text(i.text))
        for i in observations
        if i.column_key == parts.city
    }
    result = []
    for item in observations:
        before, comma, last = item.text.rpartition(",")
        if (
            comma
            and item.column_key in parts.lines
            and _STREET.search(before)
            and (
                (item.page_index, compact_text(last)) in towns
                or any(_short_for(compact_text(last), town) for _, town in towns)
            )
        ):
            item = item.model_copy(update={"text": before.strip()})
        result.append(item)
    return result


def _of_this_loan(
    pages: Pages,
    observations: Sequence[FieldObservation],
    template: TemplateConfig,
    file_stem: str,
) -> list[FieldObservation]:
    """Several loans in one file: the sanction paper with the file's number counts."""
    number = re.match(r"\d+", file_stem)
    if number is None or len(number[0]) < _LOAN_NUMBER:
        return list(observations)
    papers = {
        i.page_index
        for i in observations
        if i.page_type == "sanction_letter" and not i.doubtful_page
    }
    own = {
        index
        for index, texts in pages
        if index in papers
        and any(number[0] in re.sub(r"\D", "", t.value) for t in texts)
        and any(_RATE_WORDS.search(f"{t.section} {t.label}") for t in texts)
    }
    found = list(observations)
    spec = template.field("sanction_date")
    if spec is not None:
        dates = {
            day: (index, text)
            for index, texts in pages
            if index in own
            for text in texts
            if compact_text(text.label or text.section) in ("date", "dated")
            and (text.model_confidence or 0.0) >= _SURE
            and (day := _day(text.value)) is not None
        }
        if len(dates) == 1:
            day, (index, text) = next(iter(dates.items()))
            found.append(_found(spec, index, text, "Date", day))
    wrong: set[int] = set()
    for key in ("sanction_date", "roi"):
        told = [i for i in found if i.column_key == key and i.page_index in papers]
        if any(
            i.page_index in own
            and i.doubt is None
            and (i.model_confidence or 0.0) >= _SURE
            for i in told
        ):
            wrong |= {id(i) for i in told if i.page_index not in own}
    return [i for i in found if id(i) not in wrong]


def _listed_sanction(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Sanction letter: 01-02-2003" typed in the list of the file's documents."""
    spec = template.field("sanction_date")
    told = [i for i in observations if i.column_key == "sanction_date"]
    if spec is None or any(
        not i.doubtful_page and date_parts(i.text) is not None for i in told
    ):
        return []
    return [
        item.model_copy(
            update={
                "doubtful_page": False,
                "off_route": False,
                "page_type": spec.look_in[0] if spec.look_in else None,
            }
        )
        for item in told
        if item.page_type == "checklist"
        and _SANCTION.search(item.pdf_label or "")
        and _FULL_DATE.fullmatch(item.text.strip())
        and (item.model_confidence or 0.0) >= _SURE
    ][:1]


def _boxed_account(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """The number under "Account No." whose label was read as the heading."""
    spec = next((f for f in template.fields if f.type is FieldType.ACCOUNT), None)
    if spec is None or any(i.column_key == spec.key for i in observations):
        return []
    labels = {compact_text(label) for label in spec.synonyms}
    forms = {i.page_index for i in observations if i.page_type in _FORMS}
    found = [
        _found(spec, index, text, text.section, text.value.strip())
        for index, texts in pages
        if index in forms
        for text in texts
        if not text.label.strip()
        and compact_text(text.section) in labels
        and re.fullmatch(r"\d{9,18}", text.value.strip())
        and text.second_look != "not_found"
    ]
    return found if len({i.text for i in found}) == 1 else []


def _line_of_activity(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """What two appraisals surely state as the line of activity, whatever their kind."""
    spec = next((f for f in template.fields if f.prefer_fuller), None)
    if spec is None:
        return list(observations)
    told = [
        (index, text)
        for index, texts in pages
        for text in texts
        if (_ACTIVITY.match(text.section) or _ACTIVITY.match(text.label))
        and (text.model_confidence or 0.0) >= _SURE
        and len(compact_text(text.value)) > _SHORTEST_WORK
    ]
    shown: dict[str, set[int]] = defaultdict(set)
    for index, text in told:
        shown[compact_text(text.value)].add(index)
    often = [(n, t) for n, t in told if len(shown[compact_text(t.value)]) > 1]
    if not often:
        return list(observations)
    index, text = max(often, key=lambda pair: len(pair[1].value))
    questions = [compact_text(label) for label in spec.synonyms]
    kept = [
        i
        for i in observations
        if i.column_key != spec.key
        or any(question in compact_text(_heading(i)) for question in questions)
    ]
    label = next(iter(spec.synonyms), text.label)
    return [*kept, _found(spec, index, text, label, text.value.strip())]


def without_second_card(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """The birth date and gender of the person who gets the add-on card."""
    personal = {f.key for f in template.fields if f.youngest or f.key == "gender"}
    texts_of = dict(pages)

    def theirs(item: FieldObservation) -> bool:
        if item.column_key not in personal:
            return False
        own = [
            t
            for t in texts_of.get(item.page_index, ())
            if compact_text(t.value) == compact_text(item.text)
            and compact_text(t.label) == compact_text(item.pdf_label or "")
        ]
        return bool(own) and all(_ADD_ON.search(t.section) for t in own)

    return [i for i in observations if not theirs(i)]


def _found(
    spec: FieldSpec, index: int, text: TranscribedText, label: str, value: str
) -> FieldObservation:
    context = ValidationContext(column_key=spec.key, document_id="same-file")
    return FieldObservation(
        column_key=spec.key,
        region_id=f"stated:{index}:{spec.key}",
        page_index=index,
        bbox=text.value_box or text.piece,
        pdf_label=label,
        text=value,
        confidence=0.0,
        anchored=True,
        page_type=spec.look_in[0] if spec.look_in else None,
        in_place=True,
        model_confidence=text.model_confidence,
        validator_results=run_validators(spec.validators, value, context),
    )


def _numbers_of_the_bank(
    pages: Pages, observations: Sequence[FieldObservation]
) -> set[str]:
    """Phones in the letterhead: above "To", or under the heading of the bank."""
    kinds = {i.page_index: i.page_type for i in observations}
    found: set[str] = set()
    for index, texts in pages:
        if kinds.get(index) not in _LETTERS:
            continue
        to = next(
            (n for n, t in enumerate(texts) if compact_text(t.section) == "to"), 0
        )
        for number, text in enumerate(texts):
            own = re.sub(r"\D", "", text.value)
            if (
                len(own) >= _SHORTEST_PHONE
                and _TELEPHONE.search(f"{text.section} {text.label}")
                and (number < to or re.search(r"\bbank\b", text.section, re.I))
            ):
                found.add(own)
    return found


def _doubted(
    observations: Sequence[FieldObservation], wrong: set[int], note: str
) -> list[FieldObservation]:
    return [
        i.model_copy(update={"doubt": i.doubt or note}) if id(i) in wrong else i
        for i in observations
    ]


def _short_accounts_in_the_box(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Four digits are an account number only in the account box of a form.

    Elsewhere they are a year, an amount or a serial number; and any longer number
    of the file is the better one.
    """
    accounts = {f.key for f in template.fields if f.type is FieldType.ACCOUNT}

    def digits(item: FieldObservation) -> int:
        return sum(ch.isdigit() for ch in item.text)

    longer = {
        i.column_key
        for i in observations
        if i.column_key in accounts and digits(i) > _SHORT_ACCOUNT
    }

    def kept(item: FieldObservation) -> bool:
        if item.column_key not in accounts or digits(item) > _SHORT_ACCOUNT:
            return True
        return (
            item.column_key not in longer
            and re.fullmatch(r"\d{4}", item.text.strip()) is not None
            and item.page_type in _FORMS
            and _ACCOUNT_BOX.search(_heading(item)) is not None
            and item.second_look != "not_found"
            and (item.model_confidence or 0.0) >= _SURE
        )

    return [item for item in observations if kept(item)]


def _gender_on_most_pages(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """One ticked box read wrongly, against three pages that say the other."""
    seen: dict[str, set[int]] = defaultdict(set)
    told = [i for i in observations if i.column_key == "gender"]
    for item in told:
        word = re.search(r"\b(female|male)\b", item.text, re.IGNORECASE)
        if word:
            seen[word[1].lower()].add(item.page_index)
    if template.field("gender") is None or len(seen) != len(("male", "female")):
        return list(observations)
    less, most = sorted(seen, key=lambda word: len(seen[word]))
    if len(seen[most]) < _MANY or len(seen[most]) < 2 * len(seen[less]):
        return list(observations)
    wrong = {id(i) for i in told if re.search(rf"\b{less}\b", i.text, re.IGNORECASE)}
    return _doubted(observations, wrong, "MORE PAGES SAY THE OTHER")


def _email_with_the_name(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """Of two readings of one address, the one that holds the customer's name."""
    words = {
        word.casefold()
        for name in customer_names(observations, template)
        for word in re.findall(r"[A-Za-z]+", name)
        if len(word) >= _NAME_IN_EMAIL
    }
    words |= {
        word.casefold()
        for item in observations
        if item.column_key in template.same_person_names
        and (item.model_confidence or 0.0) >= _SURE
        for word in re.findall(r"[A-Za-z]+", item.text)
        if len(word) >= _NAME_IN_EMAIL
    }

    def held(address: str) -> int:
        return sum(word in address for word in words)

    read = [t.value.strip() for _, texts in pages for t in texts if "@" in t.value]
    named = [r for r in read if any(w in r.casefold() for w in words)]
    result = []
    for item in observations:
        spec = template.field(item.column_key)
        if spec is not None and "email" in spec.validators:
            own = item.text.strip().casefold()
            better = [
                r
                for r in named
                if edit_distance(r.casefold(), own) in (1, 2)
                and held(r.casefold()) > held(own)
            ]
            if better:
                item = item.model_copy(update={"text": better[0].lower()})
        result.append(item)
    return result


def _account_read_surer(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """An account number read unsurely, when a page shows it surely, one digit off.

    Or a number on one page only, when three pages show it with one digit changed.
    """
    on_pages: dict[str, set[int]] = defaultdict(set)
    for index, texts in pages:
        for text in texts:
            for number in re.findall(r"\d{9,}", text.value):
                on_pages[number].add(index)
    result = []
    for item in observations:
        spec = template.field(item.column_key)
        own = re.sub(r"\D", "", item.text)
        if (
            spec is not None
            and spec.type is FieldType.ACCOUNT
            and len(own) >= _SHORTEST_ACCOUNT
        ):
            labels = {compact_text(label) for label in spec.synonyms}
            surer = {
                text.value.strip()
                for index, texts in pages
                for text in texts
                if (item.model_confidence or 0.0) < _CLEAR
                and index != item.page_index
                and (text.model_confidence or 0.0) >= _SURE
                and labels & {compact_text(text.label), compact_text(text.section)}
                and edit_distance(re.sub(r"\D", "", text.value), own) == 1
            } or {
                number
                for number, shown in on_pages.items()
                if len(shown) >= _MANY * max(1, len(on_pages.get(own, ())))
                and edit_distance(number, own) == 1
            }
            if len(surer) == 1:
                value = surer.pop()
                context = ValidationContext(
                    column_key=spec.key, document_id="same-file"
                )
                checks = run_validators(spec.validators, value, context)
                item = item.model_copy(
                    update={"text": value, "validator_results": checks}
                )
        result.append(item)
    return result


def _without_title(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Mr.M.Kumar" is the title and the name."""
    return [
        i.model_copy(update={"text": _TITLE.sub("", i.text)})
        if i.column_key in template.same_person_names and _TITLE.match(i.text)
        else i
        for i in observations
    ]


def _stated(
    pages: Pages, observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "Sex: Male" and "Date of Birth: ..." on a certificate that names the customer.

    Only when nothing else answers the column; the page is of no kind that is asked.
    """
    customer = customer_names(observations, template)
    told = {i.column_key for i in observations if not i.doubtful_page}
    wanted = [
        f
        for f in template.fields
        if f.key not in told
        and (f.key == "gender" or f.youngest or f.type is FieldType.PIN)
    ]
    if not customer or not wanted or not observations:
        return []
    found = []
    for spec in wanted:
        for index, texts in pages:
            if not any(same_person(t.value, c) for t in texts for c in customer):
                continue
            for text in texts:
                label = text.label or text.section
                if (text.model_confidence or 0.0) < _SURE:
                    continue
                if spec.key == "gender":
                    match = _SEX.fullmatch(label) and re.fullmatch(
                        r"\W*((?:fe)?male)\W*", text.value, re.IGNORECASE
                    )
                elif spec.type is FieldType.PIN:
                    match = _PIN_LABEL.fullmatch(label) and re.fullmatch(
                        r"\W*([1-9]\d{5})\W*", text.value
                    )
                else:
                    match = _BORN.match(label) and _FULL_DATE.match(text.value)
                if not match:
                    continue
                found.append(_found(spec, index, text, label, match[1]))
    return found


def _name_of_most_pages(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A signature misread on one page, against the name that many pages show."""
    told = customer_names(observations, template)
    names = [i for i in observations if i.column_key in template.same_person_names]
    pages = {i.page_index for i in names if i.text in told}
    if len(pages) < _MANY:
        return list(observations)
    shown: dict[str, set[int]] = defaultdict(set)
    for item in names:
        shown[compact_text(item.text)].add(item.page_index)
    wrong = {
        id(i)
        for i in names
        if i.text not in told and _MANY * len(shown[compact_text(i.text)]) <= len(pages)
    }
    return _doubted(observations, wrong, "OTHER PAGES SHOW ANOTHER NAME")


def _fuller_work(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """ "TRADING" beside "TRADING OF GARMENTS" on one page says only half of it."""
    work = [
        i
        for i in observations
        if (spec := template.field(i.column_key)) is not None and spec.prefer_fuller
    ]
    wrong = {
        id(i)
        for i in work
        for other in work
        if other.page_index == i.page_index
        and other.text.casefold().startswith(f"{i.text.casefold().strip()} ")
    }
    return _doubted(observations, wrong, "THE PAGE SAYS MORE")


def _door(text: str) -> str:
    """ "47/43" and "No. 47-43" are one house number."""
    found = _HOUSE.match(text)
    return re.sub(r"\D", "", found[1]) if found else ""


def _home_with_its_door(
    observations: Sequence[FieldObservation], template: TemplateConfig
) -> list[FieldObservation]:
    """A first line without a house number, when a sure page has the number.

    Only when the line itself is unsure and three pages, or two sure ones,
    show the same number.
    """
    parts = template.address_parts
    spec = template.field(parts.lines[0]) if parts else None
    if parts is None or spec is None:
        return list(observations)
    homes = [
        i
        for i in observations
        if i.column_key == spec.key
        and not i.doubtful_page
        and not is_secondary(i, template, spec)
    ]
    seen: dict[str, set[int]] = defaultdict(set)
    surely: dict[str, set[int]] = defaultdict(set)
    for item in homes:
        if door := _door(item.text):
            seen[door].add(item.page_index)
            if (item.model_confidence or 0.0) >= _SURE:
                surely[door].add(item.page_index)
    sure = [
        door
        for i in homes
        if (door := _door(i.text))
        and (len(seen[door]) >= _MANY or len(surely[door]) > 1 and len(door) >= _MANY)
        and (i.model_confidence or 0.0) >= _SURE
        and i.doubt is None
    ]
    if not sure:
        return list(observations)
    best = max(sure, key=lambda number: len(seen[number]))
    wrong = {
        (i.page_index, i.section_id)
        for i in homes
        if (not _door(i.text) or _WARD.match(i.text))
        and (
            i.second_look in {"not_found", "unclear"} or _WARD.match(i.text) is not None
        )
    }
    if not wrong:
        return list(observations)
    other = [
        i
        for i in homes
        if (door := _door(i.text))
        and 2 * len(seen[door]) <= len(seen[best])
        and (i.page_type == "id_card" or (i.model_confidence or 0.0) < _SURE)
    ]
    wrong |= {(i.page_index, i.section_id) for i in other}
    wrong -= {(i.page_index, i.section_id) for i in homes if _door(i.text) == best}
    unsure = {
        id(i)
        for i in observations
        if i.column_key in parts.lines and (i.page_index, i.section_id) in wrong
    }
    return _doubted(
        observations,
        unsure | {id(i) for i in other},
        "ANOTHER PAGE SHOWS THE HOUSE NUMBER",
    )
