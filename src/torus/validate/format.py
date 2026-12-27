"""P7.1 format validators for Indian identifiers and contact fields.

Only public standards live here (ID layouts, number plans, checksums). Nothing
describes a client or a document. Each rule returns ``None`` when the value is
well-formed or a short reason code; reason codes never echo the value.

Upper/lower case is ignored where the standard is case-free, because the
validator does not rewrite the value (casing is normalised in P7.5). Look-alike
characters (O/0, I/1, S/5) are *not* folded: they fail and go to review.
"""

from __future__ import annotations

import re
from datetime import date

from torus.core.errors import ConfigError
from torus.core.models import ValidationContext
from torus.validate.base import RuleValidator, strip_separators
from torus.validate.verhoeff import verhoeff_valid

_DIGITS = re.compile(r"\d+")
_PHONE_PUNCT = re.compile(r"[\s\-()]+")


def _all_digits(s: str) -> bool:
    return _DIGITS.fullmatch(s) is not None and s.isascii()


# --- phones -----------------------------------------------------------------

_MOBILE = re.compile(r"[6-9]\d{9}")
# Landline = STD code + subscriber number = 10 digits, area codes start 1-8
# (9 is the mobile range).
_LANDLINE = re.compile(r"[1-8]\d{9}")


def _strip_country_and_trunk(digits: str, *, plus: bool) -> str:
    """Drop +91 / 91 country code and the single leading trunk 0."""
    if plus:
        digits = digits.removeprefix("91")
    elif len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def _phone_digits(value: str) -> tuple[str, bool] | None:
    s = _PHONE_PUNCT.sub("", value.strip())
    plus = s.startswith("+")
    body = s[1:] if plus else s
    if not _all_digits(body):
        return None
    return body, plus


def _indian_mobile(value: str, _ctx: ValidationContext) -> str | None:
    parsed = _phone_digits(value)
    if parsed is None:
        return "not_digits"
    digits = _strip_country_and_trunk(parsed[0], plus=parsed[1])
    if len(digits) != 10:
        return "bad_length"
    if _MOBILE.fullmatch(digits) is None:
        return "bad_prefix"
    return None


_SUBSCRIBER = re.compile(r"[2-7]\d{5,7}")


def _indian_landline(value: str, _ctx: ValidationContext) -> str | None:
    parsed = _phone_digits(value)
    if parsed is None:
        return "not_digits"
    # Forms print the STD code in its own box: the number alone is complete.
    if not parsed[1] and _SUBSCRIBER.fullmatch(parsed[0]):
        return None
    digits = _strip_country_and_trunk(parsed[0], plus=parsed[1])
    if len(digits) != 10:
        return "bad_length"
    if _LANDLINE.fullmatch(digits) is None:
        return "bad_prefix"
    return None


# --- email ------------------------------------------------------------------

_EMAIL_LOCAL = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+")
_EMAIL_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_EMAIL_TLD = re.compile(r"[A-Za-z]{2,24}")


def _email(value: str, _ctx: ValidationContext) -> str | None:
    s = value.strip()
    if s.count("@") != 1:
        return "bad_at_sign"
    local, domain = s.split("@")
    if not local or len(local) > 64 or _EMAIL_LOCAL.fullmatch(local) is None:
        return "bad_local_part"
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return "bad_local_part"
    labels = domain.split(".")
    if len(domain) > 253 or len(labels) < 2:
        return "bad_domain"
    if any(_EMAIL_LABEL.fullmatch(lab) is None for lab in labels):
        return "bad_domain"
    if _EMAIL_TLD.fullmatch(labels[-1]) is None:
        return "bad_tld"
    return None


# --- government IDs ---------------------------------------------------------

# 4th character = holder category (public PAN layout).
_PAN = re.compile(r"[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]")


def _pan(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 10:
        return "bad_length"
    return None if _PAN.fullmatch(s) else "bad_pattern"


def _aadhaar(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value)
    if not _all_digits(s):
        return "not_digits"
    if len(s) != 12:
        return "bad_length"
    if s[0] in "01":  # UIDAI never issues numbers starting 0 or 1
        return "bad_prefix"
    return None if verhoeff_valid(s) else "bad_checksum"


_EPIC = re.compile(r"[A-Z]{3}\d{7}")


def _epic(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 10:
        return "bad_length"
    return None if _EPIC.fullmatch(s) else "bad_pattern"


# State code, RTO code, 4-digit issue year, 7-digit serial.
_DL = re.compile(r"[A-Z]{2}\d{2}(?:19|20)\d{2}\d{7}")


def _driving_licence(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 15:
        return "bad_length"
    return None if _DL.fullmatch(s) else "bad_pattern"


# One series letter (never Q, X, Z) + 7 digits, first digit non-zero.
_PASSPORT = re.compile(r"[A-PR-WY][1-9]\d{6}")


def _passport(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 8:
        return "bad_length"
    return None if _PASSPORT.fullmatch(s) else "bad_pattern"


# --- banking ----------------------------------------------------------------

_IFSC = re.compile(r"[A-Z]{4}0[A-Z0-9]{6}")


def _ifsc(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 11:
        return "bad_length"
    return None if _IFSC.fullmatch(s) else "bad_pattern"


_ACCOUNT_MIN, _ACCOUNT_MAX = 9, 18  # public range across Indian banks


def _length_bound(ctx: ValidationContext, key: str, default: int) -> int:
    raw = ctx.extras.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        msg = f"validator extra {key!r} must be an integer"
        raise ConfigError(msg) from exc


def _account_number(value: str, ctx: ValidationContext) -> str | None:
    s = strip_separators(value)
    if not _all_digits(s):
        return "not_digits"
    lo = _length_bound(ctx, "min_length", _ACCOUNT_MIN)
    hi = _length_bound(ctx, "max_length", _ACCOUNT_MAX)
    if not lo <= len(s) <= hi:
        return "bad_length"
    if set(s) == {"0"}:
        return "all_zero"
    return None


# --- dates ------------------------------------------------------------------

_DATE_DMY = re.compile(r"(\d{1,2})\s*([/.\-\s])\s*(\d{1,2})\s*\2\s*(\d{4})")
_DATE_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_DATE_COMPACT = re.compile(r"(\d{2})(\d{2})(\d{4})")  # comb-box DDMMYYYY


def parse_date(value: str) -> date | str:
    """Parse day-first (Indian convention), ISO year-first or compact DDMMYYYY.

    Returns the date, or a reason code. Two-digit years are rejected as
    ambiguous. Shared with the plausibility rules (P7.4).
    """
    s = value.strip()
    joined = "".join(s.split())
    if _DATE_COMPACT.fullmatch(joined):
        s = joined  # one digit per box is often read as "12 05 19 8 5"
    if m := _DATE_ISO.fullmatch(s):
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
    elif m := _DATE_DMY.fullmatch(s):
        d, mo, y = int(m[1]), int(m[3]), int(m[4])
    elif m := _DATE_COMPACT.fullmatch(s):
        d, mo, y = int(m[1]), int(m[2]), int(m[3])
    else:
        return "bad_format"
    try:
        return date(y, mo, d)
    except ValueError:
        return "not_a_calendar_date"


def _date(value: str, _ctx: ValidationContext) -> str | None:
    """Real calendar date. Plausibility (age, ordering) is P7.4, not format."""
    parsed = parse_date(value)
    return parsed if isinstance(parsed, str) else None


# --- plain text fields -------------------------------------------------------
# Deliberately wide: they catch text that landed in the wrong column (a number as
# a name, a heading as a rate), not unusual but honest answers.


def _letters(value: str) -> int:
    return sum(ch.isalpha() for ch in value)


def _plain_name(value: str, _ctx: ValidationContext) -> str | None:
    """A person or a firm: mostly letters, but a firm may carry a number."""
    letters = _letters(value)
    if letters < 2:
        return "too_few_letters"
    digits = sum(ch.isdigit() for ch in value)
    return "mostly_digits" if "@" in value or digits > letters // 2 else None


_GENDERS = frozenset({"m", "f", "male", "female", "transgender", "other", "others"})


def _gender(value: str, _ctx: ValidationContext) -> str | None:
    word = re.sub(r"[^a-z]", "", value.casefold())
    return None if word in _GENDERS else "not_a_gender"


def _place_name(value: str, _ctx: ValidationContext) -> str | None:
    if _letters(value) < 2:
        return "too_few_letters"
    return "has_digits" if any(ch.isdigit() for ch in value) else None


def _address_text(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value)
    if not any(ch.isalnum() for ch in s):
        return "no_text"
    if "@" in s:
        return "looks_like_email"
    return "looks_like_phone" if _DIGITS.fullmatch(s) and len(s) >= 8 else None


_STD_CODE = re.compile(r"0?[1-9]\d{1,3}")


def _std_code(value: str, _ctx: ValidationContext) -> str | None:
    return None if _STD_CODE.fullmatch(strip_separators(value)) else "bad_pattern"


# Listing status, industry code, state, year, ownership, registration number.
_CIN = re.compile(r"[LU]\d{5}[A-Z]{2}(?:18|19|20)\d{2}[A-Z]{3}\d{6}")


def _cin(value: str, _ctx: ValidationContext) -> str | None:
    s = strip_separators(value).upper()
    if len(s) != 21:
        return "bad_length"
    return None if _CIN.fullmatch(s) else "bad_pattern"


def _ration_card(value: str, _ctx: ValidationContext) -> str | None:
    """States number them differently: only length and characters are common."""
    s = re.sub(r"[^0-9A-Za-z]", "", value)
    if not any(ch.isdigit() for ch in s):
        return "no_digits"
    return None if 5 <= len(s) <= 20 else "bad_length"


_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_MAX_RATE = 60.0


def _interest_rate(value: str, _ctx: ValidationContext) -> str | None:
    """A rate, or a formula with one ("base rate + 2.5%")."""
    numbers = [float(n) for n in _NUMBER.findall(value)]
    if not numbers:
        return "no_number"
    return "out_of_range" if max(numbers) > _MAX_RATE else None


def _short_text(value: str, _ctx: ValidationContext) -> str | None:
    return None if _letters(value) >= 2 else "too_few_letters"


FORMAT_VALIDATORS: tuple[RuleValidator, ...] = (
    RuleValidator("plain_name", _plain_name),
    RuleValidator("gender", _gender),
    RuleValidator("place_name", _place_name),
    RuleValidator("address_text", _address_text),
    RuleValidator("std_code", _std_code),
    RuleValidator("cin", _cin),
    RuleValidator("ration_card", _ration_card),
    RuleValidator("interest_rate", _interest_rate),
    RuleValidator("short_text", _short_text),
    RuleValidator("indian_mobile", _indian_mobile),
    RuleValidator("indian_landline", _indian_landline),
    RuleValidator("email", _email),
    RuleValidator("pan", _pan),
    RuleValidator("aadhaar", _aadhaar),
    RuleValidator("epic", _epic),
    RuleValidator("driving_licence", _driving_licence),
    RuleValidator("passport", _passport),
    RuleValidator("ifsc", _ifsc),
    RuleValidator("account_number", _account_number),
    RuleValidator("date", _date),
)
