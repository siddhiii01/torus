"""Deterministic matching of OCR words to configured field labels."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import hypot

from torus.config.schemas import FieldSpec
from torus.core.models import BBox
from torus.readers.classic.common import OcrWord

_MAX_VARIANTS = 64


@dataclass(frozen=True)
class WordLabelMatch:
    """One configured label occurrence matched against OCR words."""

    field_key: str
    label_text: str
    words: tuple[OcrWord, ...]
    bbox: BBox
    method: str
    score: float


def normalize_label(text: str) -> str:
    """Canonicalize label text without changing its semantic characters."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    chars = [
        " " if unicodedata.category(char)[0] in {"P", "S"} else char
        for char in normalized
    ]
    return " ".join("".join(chars).split())


def match_label_words(
    words: Sequence[OcrWord],
    fields: Sequence[FieldSpec],
    *,
    fuzzy_threshold: float,
    confusion_map: Mapping[str, Sequence[str]] | None = None,
    max_candidates: int = 3,
    vertical_overlap_min: float = 0.35,
    page_type: str | None = None,
) -> list[WordLabelMatch]:
    """Find exact or thresholded fuzzy label occurrences, retaining duplicates."""
    if not 0.0 <= fuzzy_threshold <= 1.0:
        raise ValueError("fuzzy_threshold must be in [0, 1]")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")

    groups = _word_lines(words, vertical_overlap_min=vertical_overlap_min)
    confusion_variants = _build_confusion_variants(confusion_map or {})
    all_matches: dict[
        tuple[str, tuple[float, float, float, float]], WordLabelMatch
    ] = {}

    for field in fields:
        if page_type is not None and field.look_in and page_type not in field.look_in:
            continue
        labels = [field.excel_header, *field.synonyms]
        normalized_labels = {
            normalized: label
            for label in labels
            if (normalized := normalize_label(label))
        }
        for line in groups:
            for normalized_label, _label in normalized_labels.items():
                target_tokens = normalized_label.split()
                for start in range(len(line)):
                    span_words: list[OcrWord] = []
                    span_tokens: list[str] = []
                    for end in range(
                        start, min(len(line), start + len(target_tokens) + 1)
                    ):
                        word_tokens = normalize_label(line[end].text).split()
                        if not word_tokens:
                            continue
                        span_words.append(line[end])
                        span_tokens.extend(word_tokens)
                        if len(span_tokens) > len(target_tokens) + 1:
                            break
                        if not span_tokens:
                            continue
                        normalized_span = " ".join(span_tokens)
                        exact = normalized_span == normalized_label
                        score = (
                            1.0
                            if exact
                            else _similarity(
                                normalized_span,
                                normalized_label,
                                confusion_variants,
                            )
                        )
                        if not exact and score < fuzzy_threshold:
                            continue
                        bbox = _union_box([word.bbox for word in span_words])
                        match = WordLabelMatch(
                            field_key=field.key,
                            label_text=" ".join(word.text for word in span_words),
                            words=tuple(span_words),
                            bbox=bbox,
                            method="matched_exact" if exact else "matched_fuzzy",
                            score=score,
                        )
                        key = (
                            field.key,
                            (bbox.x0, bbox.y0, bbox.x1, bbox.y1),
                        )
                        prior = all_matches.get(key)
                        if prior is None or _match_rank(match) > _match_rank(prior):
                            all_matches[key] = match

    by_field: dict[str, list[WordLabelMatch]] = {}
    for match in all_matches.values():
        by_field.setdefault(match.field_key, []).append(match)

    results: list[WordLabelMatch] = []
    field_by_key = {field.key: field for field in fields}
    all_rankable = list(all_matches.values())
    for field in fields:
        if page_type is not None and field.look_in and page_type not in field.look_in:
            continue
        ranked = sorted(
            by_field.get(field.key, []),
            key=lambda match: (
                0 if match.method == "matched_exact" else 1,
                -match.score,
                -len(match.words),
                _position_distance(match, field_by_key[field.key]),
                _neighbor_distance(match, all_rankable),
                match.bbox.y0,
                match.bbox.x0,
            ),
        )
        selected: list[WordLabelMatch] = []
        used_words: set[tuple[str, float, float, float, float, int]] = set()
        for match in ranked:
            signatures = {_word_signature(word) for word in match.words}
            if signatures & used_words:
                continue
            selected.append(match)
            used_words.update(signatures)
            if len(selected) == max_candidates:
                break
        results.extend(selected)
    return results


def words_within_box(words: Sequence[OcrWord], box: BBox) -> list[str]:
    """Return OCR words whose centres lie in ``box`` in reading order."""
    return [word.text for word in words_in_box(words, box)]


def words_in_box(words: Sequence[OcrWord], box: BBox) -> list[OcrWord]:
    """Return OCR word records whose centres lie in ``box`` in reading order."""
    selected = [
        word
        for word in words
        if box.x0 <= _centre_x(word.bbox) <= box.x1
        and box.y0 <= _centre_y(word.bbox) <= box.y1
    ]
    selected.sort(key=lambda word: (_centre_y(word.bbox), word.bbox.x0))
    return selected


def _word_lines(
    words: Sequence[OcrWord], *, vertical_overlap_min: float
) -> list[list[OcrWord]]:
    ordered = sorted(
        words,
        key=lambda word: (_centre_y(word.bbox), word.bbox.x0),
    )
    lines: list[list[OcrWord]] = []
    for word in ordered:
        best_line: list[OcrWord] | None = None
        best_overlap = 0.0
        for line in lines:
            overlap = _vertical_overlap(
                word.bbox, _union_box([item.bbox for item in line])
            )
            if overlap >= vertical_overlap_min and overlap > best_overlap:
                best_line = line
                best_overlap = overlap
        if best_line is None:
            lines.append([word])
        else:
            best_line.append(word)
    for line in lines:
        line.sort(key=lambda word: word.bbox.x0)
    return lines


def _vertical_overlap(first: BBox, second: BBox) -> float:
    intersection = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
    denominator = min(first.y1 - first.y0, second.y1 - second.y0)
    return intersection / denominator if denominator > 0 else 0.0


def _union_box(boxes: Sequence[BBox]) -> BBox:
    return BBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )


def _centre_x(box: BBox) -> float:
    return (box.x0 + box.x1) / 2.0


def _centre_y(box: BBox) -> float:
    return (box.y0 + box.y1) / 2.0


def _build_confusion_variants(
    confusion_map: Mapping[str, Sequence[str]],
) -> dict[str, frozenset[str]]:
    replacements: dict[str, set[str]] = {}
    for source, alternatives in confusion_map.items():
        source_text = normalize_label(source)
        if len(source_text) != 1:
            raise ValueError("confusion-map keys must normalize to one character")
        for alternative in alternatives:
            target_text = normalize_label(alternative)
            if len(target_text) != 1:
                raise ValueError(
                    "confusion-map alternatives must normalize to one character"
                )
            replacements.setdefault(source_text, set()).add(target_text)
            replacements.setdefault(target_text, set()).add(source_text)

    variants: dict[str, frozenset[str]] = {}
    for source, targets in replacements.items():
        variants[source] = frozenset(targets)
    return variants


def _expand_once(text: str, replacements: Mapping[str, frozenset[str]]) -> set[str]:
    variants = {text}
    for index, character in enumerate(text):
        for replacement in replacements.get(character, ()):
            variants.add(text[:index] + replacement + text[index + 1 :])
            if len(variants) >= _MAX_VARIANTS:
                return variants
    return variants


def _similarity(
    observed: str,
    expected: str,
    replacements: Mapping[str, frozenset[str]],
) -> float:
    observed_variants = _expand_once(observed, replacements)
    expected_variants = _expand_once(expected, replacements)
    return max(
        SequenceMatcher(None, left, right, autojunk=False).ratio()
        for left in observed_variants
        for right in expected_variants
    )


def _match_rank(match: WordLabelMatch) -> tuple[int, float, int]:
    return (
        1 if match.method == "matched_exact" else 0,
        match.score,
        len(match.words),
    )


def _word_signature(
    word: OcrWord,
) -> tuple[str, float, float, float, float, int]:
    return (
        word.text,
        word.bbox.x0,
        word.bbox.y0,
        word.bbox.x1,
        word.bbox.y1,
        word.line,
    )


def _position_distance(match: WordLabelMatch, field: FieldSpec) -> float:
    prior = field.position_prior
    if prior is None:
        return 0.0
    return hypot(
        _centre_x(match.bbox) - _centre_x(prior),
        _centre_y(match.bbox) - _centre_y(prior),
    )


def _neighbor_distance(
    match: WordLabelMatch, other_matches: Sequence[WordLabelMatch]
) -> float:
    distances = [
        (
            (_centre_x(match.bbox) - _centre_x(other.bbox)) ** 2
            + (_centre_y(match.bbox) - _centre_y(other.bbox)) ** 2
        )
        ** 0.5
        for other in other_matches
        if other.field_key != match.field_key
    ]
    return min(distances) if distances else 0.0
