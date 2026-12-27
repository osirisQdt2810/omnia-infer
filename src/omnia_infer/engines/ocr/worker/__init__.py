"""The text-recognition worker, run by ``python -m omnia_infer.engines.ocr.worker``: one page in (an
image, or a PDF's page), its text out with its layout (1.6, D51).

    __main__.py   the process entry point: ``app.main()``
    app.py        OcrApp, main(), parse_args(): the ``POST /v1/ocr`` front; ``--reader`` picks
                  the reader
    reading.py    OcrWorker, OcrRequest, RequestError: one reader, one page a request
    document.py   DocumentPage, DocumentError: an image, or a PDF's page rendered at a dpi
    layout/       Box, Word, TextLine, ReadingOrder, PageLayout: reading order, blocks and text
    readers/      the Reader ABC: PP-OCRv6 on ONNX Runtime, and Apple's Vision on macOS
"""

from omnia_infer.engines.ocr.worker.app import OcrApp, main, parse_args
from omnia_infer.engines.ocr.worker.document import DocumentError, DocumentPage
from omnia_infer.engines.ocr.worker.reading import OcrRequest, OcrWorker, RequestError

__all__ = ["DocumentError", "DocumentPage", "OcrApp", "OcrRequest", "OcrWorker", "RequestError",
           "main", "parse_args"]
