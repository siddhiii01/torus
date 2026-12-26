"""Text-cue matching for page-type scoring (config-driven, no hard-coded labels)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from torus.config.schemas import PageTypesConfig, PageTypeSpec

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")


def normalize_text(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace for cue matching."""
    lowered = text.casefold()
    cleaned = _NON_ALNUM.sub(" ", lowered)
    return _WS.sub(" ", cleaned).strip()


def cue_match_score(page_text: str, cues: Sequence[str]) -> float:
    """Fraction of cue phrases found in a short token window of page text.

    A cue matches when at least 75% of its normalised words occur in any window
    of at most cue length + 1. This tolerates one inserted OCR token without
    treating a phrase appearing far apart on a page as a match.
    """
    if not cues:
        return 0.0
    page_tokens = normalize_text(page_text).split()
    if not page_tokens:
        return 0.0
    hits = sum(_cue_in_token_window(page_tokens, cue) for cue in cues)
    return hits / len(cues)


def _cue_in_token_window(page_tokens: Sequence[str], cue: str) -> bool:
    cue_tokens = normalize_text(cue).split()
    if not cue_tokens:
        return False
    window_size = len(cue_tokens) + 1
    needed = (3 * len(cue_tokens) + 3) // 4
    cue_counts = Counter(cue_tokens)
    last_start = max(0, len(page_tokens) - window_size)
    for start in range(last_start + 1):
        window_counts = Counter(page_tokens[start : start + window_size])
        overlap = sum((cue_counts & window_counts).values())
        if overlap >= needed:
            return True
    return False


def text_cue_scores(
    page_text: str,
    page_types: PageTypesConfig | Sequence[PageTypeSpec],
) -> dict[str, float]:
    """Per page-type text-cue score in ``[0, 1]``."""
    specs: Sequence[PageTypeSpec]
    if isinstance(page_types, PageTypesConfig):
        specs = page_types.page_types
    else:
        specs = page_types
    return {spec.id: cue_match_score(page_text, spec.text_cues) for spec in specs}
