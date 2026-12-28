"""Pages made here (``scripts/bench/ocr_engines.py``'s, public-domain text), read by an engine for
real through ``PageReading``: what every page-reading engine is held to in its own environment."""

from __future__ import annotations

import io

import pytest

from omnia_infer.engines.ocr.worker.base import PageReader
from omnia_infer.engines.ocr.worker.reading import OcrRequest, PageReading

MADE_PAGES = ("1col-clean", "2col-scan")
#: The most character errors a reader may make on the clean and scanned pages.
MAX_CER = 0.02


def _encoded(image, kind: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=kind, **({"resolution": 200} if kind == "PDF" else {}))
    return buffer.getvalue()


def reads_in_order(reader: PageReader, name: str) -> None:
    """The made page ``name`` as a PNG and as a PDF: its words, each column in order."""
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    pytest.importorskip("pypdfium2")
    from scripts.bench.ocr_engines import PageMaker, TextScore

    page = next(page for page in PageMaker().pages() if page.name == name)
    for kind in ("PNG", "PDF"):
        reply = PageReading(reader).read(OcrRequest(_encoded(page.image, kind), "en", 0, 200))
        assert reply["reader"] == reader.name and reply["pages"] == 1
        assert TextScore.cer(reply["text"], page.truth) < MAX_CER, reply["text"]
        words = [w for block in reply["blocks"] for line in block["lines"]
                 for w in line["words"]]
        assert words and all(0.0 <= w["confidence"] <= 1.0 and len(w["bbox"]) == 4
                             for w in words)
    if name.startswith("2col"):  # the left column's last paragraph before the right's first
        assert reply["text"].index("impatiently") < reply["text"].index("You want to tell")
