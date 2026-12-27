"""PDF ingest via PyMuPDF: render pages at config dpi, assess text layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torus.config.schemas import IngestConfig
from torus.core.errors import IngestError
from torus.core.models import Page
from torus.ingest.embedded_text import PageEmbeddedText, assess_pdf_page_text


def load_pdf_pages(
    path: Path,
    *,
    dpi: int,
    ingest_config: IngestConfig,
) -> tuple[list[Page], list[PageEmbeddedText]]:
    """Render PDF pages (up to ``max_pages``) and assess embedded text usability.

    Blank pages are kept. Password-protected PDFs raise :class:`IngestError`.
    """
    import pymupdf

    # pymupdf ships without stubs; treat the handle as Any.
    try:
        doc: Any = pymupdf.open(path)  # type: ignore[no-untyped-call]
    except Exception as exc:  # noqa: BLE001 — surface as IngestError
        raise IngestError(f"cannot open PDF: {path.name}") from exc

    try:
        if getattr(doc, "needs_pass", False):
            raise IngestError(f"password-protected PDF: {path.name}")

        pages: list[Page] = []
        embedded: list[PageEmbeddedText] = []
        page_count = int(doc.page_count)
        if ingest_config.max_pages is not None:
            page_count = min(page_count, ingest_config.max_pages)
        for index in range(page_count):
            pdf_page = doc[index]
            image = _render_page(pdf_page, dpi=dpi, pymupdf=pymupdf)
            width, height = image.size
            page = Page(
                index=index,
                width=width,
                height=height,
                two_tone=_is_two_tone(pdf_page),
                scan_dpi=_scan_dpi(pdf_page),
            )
            page.bind_image(image, source_image_version=f"pdf_render_{dpi}dpi_rgb")
            pages.append(page)
            embedded.append(assess_pdf_page_text(pdf_page, index, ingest_config))
        return pages, embedded
    finally:
        doc.close()


def _render_page(pdf_page: Any, *, dpi: int, pymupdf: Any) -> Any:
    """Render one PDF page to an RGB PIL image at ``dpi``."""
    from PIL import Image

    try:
        scan_dpi = _low_scan_dpi(pdf_page, dpi)
        pix = pdf_page.get_pixmap(
            dpi=scan_dpi or dpi, colorspace=pymupdf.csRGB, alpha=False
        )
    except Exception as exc:  # noqa: BLE001
        raise IngestError("failed to render PDF page") from exc
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if scan_dpi is None:
        return image
    # The renderer enlarges pixels as blocks; resampling keeps strokes smooth.
    size = (
        round(pdf_page.rect.width * dpi / 72),
        round(pdf_page.rect.height * dpi / 72),
    )
    return image.resize(size, Image.Resampling.LANCZOS)


def _scan_dpi(pdf_page: Any) -> int | None:
    """Real resolution of the largest picture that covers most of the page."""
    page = pdf_page.rect
    for image in pdf_page.get_image_info():
        x0, y0, x1, y1 = image["bbox"]
        if (x1 - x0) * (y1 - y0) >= 0.5 * page.width * page.height:
            return max(1, round(72 * int(image["width"]) / float(x1 - x0)))
    return None


def _is_two_tone(pdf_page: Any) -> bool:
    """Every picture on the page has one bit per dot, as a fax-style scan does."""
    images = pdf_page.get_image_info()
    return bool(images) and all(
        image["bpc"] == 1 and image["colorspace"] == 1 for image in images
    )


def _low_scan_dpi(pdf_page: Any, dpi: int) -> int | None:
    """Resolution of a page that is only one scan coarser than ``dpi``, else None."""
    images = pdf_page.get_image_info()
    if len(images) != 1:
        return None
    x0, y0, x1, y1 = images[0]["bbox"]
    page = pdf_page.rect
    if (x1 - x0) * (y1 - y0) < 0.9 * page.width * page.height:
        return None
    # Real text or drawings on top need the full resolution (type 3 = hidden OCR).
    if any(span["type"] != 3 for span in pdf_page.get_texttrace()):
        return None
    if pdf_page.get_drawings():
        return None
    scan_dpi = round(72 * images[0]["width"] / (x1 - x0))
    return scan_dpi if 50 <= scan_dpi < dpi * 0.95 else None
