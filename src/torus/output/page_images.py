"""Pictures of what was sent to the model and where its values were found.

Made only on request, beside the workbook. They are customer documents: never
logged, never committed. Nothing here can change or stop a run.

    images/<file>/page_01_<type>/1_cleaned_page.jpg      after clean-up
                                 2_sent_piece_1_of_6.jpg exactly what was sent
                                 3_values_marked.jpg     numbered rectangles

The model returns text without positions, so a rectangle comes from local word
detection: green is the value itself, orange only its printed label (typical for
handwriting), and a value found by neither is listed with its piece.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from torus.core.models import BBox, FieldLocalization, FieldLocalizationBatch
from torus.logging import get_logger

log = get_logger(__name__)
Word = tuple[str, BBox]
WordFinder = Callable[[Image.Image], Sequence[Word]]

EXACT = "exact"
LABEL = "label"
NOWHERE = "piece"
_COLOURS = {EXACT: (0, 140, 0), LABEL: (225, 110, 0), NOWHERE: (90, 90, 90)}
_NOTES = {
    EXACT: "value is in the box",
    LABEL: "box is the label; value is next to it",
    NOWHERE: "position not found",
}
_PIECE_COLOUR = (40, 90, 220)
_LIKE = 0.8
_SHORTEST = 4  # "M" or "Yes" would match anywhere on the page
_VIEW_SIDE = 2000


def _compact(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _union(boxes: Sequence[BBox]) -> BBox:
    return BBox(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )


def find_text(text: str, words: Sequence[Word]) -> list[tuple[float, BBox]]:
    """Runs of neighbouring words that read like ``text``, the best first."""
    wanted = _compact(text)
    if len(wanted) < _SHORTEST:
        return []
    found: list[tuple[float, BBox]] = []
    for start in range(len(words)):
        joined = ""
        for end in range(start, len(words)):
            joined += _compact(words[end][0])
            if len(joined) > 1.3 * len(wanted):
                break
            if len(joined) < 0.7 * len(wanted):
                continue
            score = SequenceMatcher(None, joined, wanted).ratio()
            if score >= _LIKE:
                box = _union([word[1] for word in words[start : end + 1]])
                found.append((score, box))
    return sorted(found, key=lambda item: -item[0])


def label_places(item: FieldLocalization, words: Sequence[Word]) -> list[BBox]:
    """Where this value's label is printed: one place, or several when unclear.

    Forms repeat labels (home and office address), so the label must follow the
    heading of the value's own section when that heading can be found.
    """
    found = find_text(item.field_label, words)
    labels: list[BBox] = []
    for score, box in found:
        same = any(abs(box.y0 - b.y0) < 0.01 and box.x0 < b.x1 for b in labels)
        if score >= found[0][0] - 0.1 and not same:
            labels.append(box)
    headings = [box for _, box in find_text(item.section_id, words)]
    pairs = [
        (label.y0 - heading.y0, index)
        for index, label in enumerate(labels)
        for heading in headings
        if label.y0 >= heading.y0 - 0.005
    ]
    if headings:
        return [labels[min(pairs)[1]]] if pairs else []
    return labels


def locate_value(item: FieldLocalization, words: Sequence[Word]) -> tuple[str, BBox]:
    """How the value was located on the page, and the rectangle to draw."""
    piece = item.value_bbox
    inside = [
        word
        for word in words
        if piece.x0 <= (word[1].x0 + word[1].x1) / 2 <= piece.x1
        and piece.y0 <= (word[1].y0 + word[1].y1) / 2 <= piece.y1
    ]
    labels = label_places(item, inside)
    values = find_text(item.value, inside)
    if values:
        best = [box for score, box in values if score == values[0][0]]
        if labels:
            near = labels[0]
            best.sort(key=lambda b: abs(b.y0 - near.y0) + abs(b.x0 - near.x1))
        # Printed in several places and no label to tell them apart: do not point.
        if labels or len({(b.x0, b.y0) for b in best}) == 1:
            return EXACT, best[0]
    if len(labels) == 1:
        return LABEL, labels[0]
    return NOWHERE, piece


class PageImages:
    """Writes the pictures of one input file into its own folder."""

    def __init__(
        self,
        folder: Path,
        *,
        names: Mapping[str, str],
        find_words: WordFinder | None = None,
    ) -> None:
        self._folder = folder
        self._names = names
        self._find_words = find_words
        self._pages: dict[int, Path] = {}
        self._sent: dict[int, int] = {}
        self._pieces: dict[int, list[tuple[str, BBox]]] = {}
        # Only pictures an earlier run made: they would mix with the new ones.
        for old in folder.glob("page_*/[123]_*.jpg"):
            try:
                old.unlink()
                if not any(old.parent.iterdir()):
                    old.parent.rmdir()
            except OSError:
                log.warning("page_image_not_replaced", stage="images")

    def page(self, index: int, page_type: str | None, image: object) -> None:
        kind = re.sub(r"[^\w-]+", "_", page_type or "unknown_type")
        self._pages[index] = self._folder / f"page_{index + 1:02d}_{kind}"
        self._save(index, "1_cleaned_page", image)

    def sent(self, index: int, name: str, piece: BBox, image: object) -> None:
        """Keep one piece, named after its place, just before it is sent."""
        label = re.sub(r"[^\w]+", "_", name.replace("/", " of ")).strip("_")
        self._pieces.setdefault(index, []).append((name, piece))
        self._save(index, f"2_sent_{label}", image)

    def values(self, index: int, image: object, batch: FieldLocalizationBatch) -> None:
        if not isinstance(image, Image.Image):
            return
        try:
            words = self._find_words(image) if self._find_words is not None else []
        except Exception as exc:  # noqa: BLE001 - a picture must never stop a run
            log.warning("page_words_failed", stage="images", error=type(exc).__name__)
            words = []
        try:
            marked = self._mark(index, image, batch.fields, words)
        except Exception as exc:  # noqa: BLE001
            log.warning("page_marks_failed", stage="images", error=type(exc).__name__)
            return
        self._save(index, "3_values_marked", marked)

    def _save(self, index: int, name: str, image: object) -> None:
        folder = self._pages.get(index)
        if folder is None or not isinstance(image, Image.Image):
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(folder / f"{name}.jpg", quality=90)
        except OSError as exc:
            log.warning("page_image_failed", stage="images", error=type(exc).__name__)

    def _mark(
        self,
        index: int,
        image: Image.Image,
        fields: Sequence[FieldLocalization],
        words: Sequence[Word],
    ) -> Image.Image:
        page = image.convert("RGB")
        page.thumbnail((_VIEW_SIDE, _VIEW_SIDE))
        font = _font(20)
        wide = 900
        rows = 34 * (4 + 2 * len(fields))
        canvas = Image.new("RGB", (page.width + wide, max(page.height, rows)), "white")
        canvas.paste(page, (0, 0))
        draw = ImageDraw.Draw(canvas)

        def pixels(box: BBox) -> tuple[int, int, int, int]:
            return (
                round(box.x0 * page.width),
                round(box.y0 * page.height),
                round(box.x1 * page.width),
                round(box.y1 * page.height),
            )

        pieces = self._pieces.get(index, [])
        for number, (name, piece) in enumerate(pieces):
            x0, y0, x1, y1 = pixels(piece)
            inset = 2 + 3 * (number % 3)  # pieces overlap: keep the lines apart
            draw.rectangle(
                (x0 + inset, y0 + inset, x1 - inset, y1 - inset), outline=_PIECE_COLOUR
            )
            draw.text((x0 + 12, y0 + 10), name, fill=_PIECE_COLOUR, font=font)
        left = page.width + 16
        draw.text(
            (left, 10),
            "GREEN: value   ORANGE: its label   BLUE: piece sent",
            fill="black",
            font=font,
        )
        y = 60
        for number, item in enumerate(fields, start=1):
            how, box = locate_value(item, words)
            colour = _COLOURS[how]
            where = _NOTES[how]
            if how == NOWHERE:
                holder = next((n for n, p in pieces if p == item.value_bbox), "page")
                where = f"{where}; somewhere in {holder}"
            else:
                x0, y0, x1, y1 = pixels(box)
                draw.rectangle(
                    (x0 - 4, y0 - 4, x1 + 4, y1 + 4), outline=colour, width=3
                )
                draw.text(
                    (x0 - 4, max(0, y0 - 28)), str(number), fill=colour, font=font
                )
            name = self._names.get(item.field_key, item.field_key)
            draw.text((left, y), f"{number}. {name}: {item.value}"[:85], colour, font)
            draw.text((left + 30, y + 28), f"({where})", (110, 110, 110), font)
            y += 68
        return canvas


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)
