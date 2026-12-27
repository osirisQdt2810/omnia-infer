"""What every page-reading engine runs (1.6, D51): one page in (an image, or a PDF's page), its text
out with its layout.

    front.py     OcrFront: ``POST /v1/ocr``
    reading.py   PageReading, OcrRequest: one page a request, one at a time
    document.py  DocumentPage, DocumentError: an image, or a PDF's page rendered at a dpi
    layout/      Box, Word, TextLine, ReadingOrder, PageLayout: reading order, blocks and text
    base.py      What such an engine implements: a page's image in, its lines out.
"""
