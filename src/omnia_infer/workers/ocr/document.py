"""``DocumentPage``: the one page a request reads, as an RGB image, from a PNG or JPEG (or any
image Pillow opens) or one page of a PDF rendered at the request's dpi (1.6, D51).

Holds: ``DocumentError``, ``DocumentPage``.

Pillow and pypdfium2 (PDFium, the PDF engine Chrome uses) are the engine env's own packages,
imported where they are used; an image's EXIF orientation is applied, so a phone's photo of a
page is read upright.
"""

from __future__ import annotations

import dataclasses
import io
from typing import Any

#: The most pixels one page may have once decoded or rendered (an A4 page at 600 dpi is ~35 M).
MAX_PIXELS = 50_000_000
#: A PDF page's resolution: the default, and the range a request may ask for.
DEFAULT_DPI = 200
DPI_RANGE = (72, 600)


class DocumentError(ValueError):
    """A file this worker cannot read a page from (not an image or a PDF, no such page, too
    big); the message says which."""


@dataclasses.dataclass(frozen=True)
class DocumentPage:
    """One page to read: its image, its index, the document's page count, and the dpi it was
    rendered at (0 for an image, which is read at its own size)."""

    image: Any
    index: int
    pages: int
    dpi: int

    @classmethod
    def open(cls, data: bytes, page: int = 0, dpi: int = DEFAULT_DPI) -> "DocumentPage":
        """Page ``page`` (from 0) of ``data``: a PDF's, rendered at ``dpi``; an image is its own
        only page.

        Raises:
            DocumentError: not an image or a PDF, a page it does not have, a dpi out of range,
                or more than :data:`MAX_PIXELS`.
        """
        if not data:
            raise DocumentError("file is required: a PNG or JPEG image, or a PDF")
        if page < 0:
            raise DocumentError("page counts from 0")
        if data[:5] == b"%PDF-":
            if not DPI_RANGE[0] <= dpi <= DPI_RANGE[1]:
                raise DocumentError(f"dpi must be from {DPI_RANGE[0]} to {DPI_RANGE[1]}")
            return cls._pdf_page(data, page, dpi)
        if page != 0:
            raise DocumentError("an image has one page, 0")
        return cls(cls._image(data), 0, 1, 0)

    @staticmethod
    def _image(data: bytes) -> Any:
        from PIL import Image, ImageOps, UnidentifiedImageError

        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except Image.DecompressionBombError as exc:
            raise DocumentError(f"the image is over {MAX_PIXELS // 1_000_000} million "
                                "pixels") from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise DocumentError("not an image this worker reads: send a PNG or JPEG image, "
                                "or a PDF") from exc
        if image.width * image.height > MAX_PIXELS:
            raise DocumentError(f"the image is over {MAX_PIXELS // 1_000_000} million pixels")
        return ImageOps.exif_transpose(image).convert("RGB")

    @classmethod
    def _pdf_page(cls, data: bytes, page: int, dpi: int) -> "DocumentPage":
        import pypdfium2

        try:
            document = pypdfium2.PdfDocument(data)
        except pypdfium2.PdfiumError as exc:
            raise DocumentError(f"not a PDF this worker reads: {exc}") from exc
        try:
            pages = len(document)
            if page >= pages:
                raise DocumentError(f"page {page} is not in the PDF: it has {pages} "
                                    f"page{'s' if pages != 1 else ''}, from 0")
            pdf_page = document[page]
            width, height = pdf_page.get_size()  # in points, 72 to the inch
            scale = dpi / 72
            if width * scale * height * scale > MAX_PIXELS:
                raise DocumentError(f"page {page} at {dpi} dpi is over "
                                    f"{MAX_PIXELS // 1_000_000} million pixels; ask a lower dpi")
            image = pdf_page.render(scale=scale).to_pil().convert("RGB")
        finally:
            document.close()
        return cls(image, page, pages, dpi)
