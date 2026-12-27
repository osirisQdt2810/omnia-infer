"""``DocumentPage``: what is refused before any decoder is imported, and (where Pillow and
pypdfium2 are installed: an OCR engine's env) an image and a PDF's page."""

from __future__ import annotations

import io

import pytest

from omnia_infer.engines.ocr.worker.document import DocumentError, DocumentPage


@pytest.mark.parametrize("data, page, dpi, message", [
    (b"", 0, 200, "file is required"),
    (b"\x89PNG", -1, 200, "page counts from 0"),
    (b"\x89PNG", 1, 200, "an image has one page"),
    (b"%PDF-1.7", 0, 50, "dpi must be from 72 to 600"),
    (b"%PDF-1.7", 0, 601, "dpi must be from 72 to 600"),
])
def test_refused_before_it_is_decoded(data, page, dpi, message):
    with pytest.raises(DocumentError, match=message):
        DocumentPage.open(data, page, dpi)


def _png(size=(40, 30), orientation: int = 0) -> bytes:
    from PIL import Image

    image = Image.new("RGB", size, "white")
    buffer = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    image.save(buffer, format="JPEG" if orientation else "PNG", exif=exif.tobytes())
    return buffer.getvalue()


def test_an_image_is_its_own_only_page():
    pytest.importorskip("PIL")
    page = DocumentPage.open(_png())
    assert (page.index, page.pages, page.dpi, page.image.size, page.image.mode) == (
        0, 1, 0, (40, 30), "RGB")


def test_a_photo_is_turned_upright_by_its_exif_orientation():
    pytest.importorskip("PIL")
    assert DocumentPage.open(_png(orientation=6)).image.size == (30, 40)


def test_bytes_that_are_no_image_are_refused():
    pytest.importorskip("PIL")
    with pytest.raises(DocumentError, match="not an image this worker reads"):
        DocumentPage.open(b"GIF? no")


def _pdf(pages: int, size=(612, 792)) -> bytes:  # US letter, in points
    import pypdfium2

    document = pypdfium2.PdfDocument.new()
    for _ in range(pages):
        document.new_page(*size)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_a_pdf_page_is_rendered_at_its_dpi():
    pytest.importorskip("pypdfium2")
    page = DocumentPage.open(_pdf(3), 2, 100)
    assert (page.index, page.pages, page.dpi) == (2, 3, 100)
    assert page.image.size == (850, 1100)


def test_a_page_the_pdf_does_not_have_is_refused():
    pytest.importorskip("pypdfium2")
    with pytest.raises(DocumentError, match="page 3 is not in the PDF: it has 3 pages"):
        DocumentPage.open(_pdf(3), 3)


def test_a_page_too_big_at_its_dpi_is_refused():
    pytest.importorskip("pypdfium2")
    with pytest.raises(DocumentError, match="ask a lower dpi"):  # 10200 x 13200 pixels
        DocumentPage.open(_pdf(1, (1224, 1584)), 0, 600)
