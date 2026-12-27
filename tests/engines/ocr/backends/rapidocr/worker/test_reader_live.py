"""This engine's two readers for real (1.6, D51): a made page (``scripts/bench/ocr_engines.py``'s,
public-domain text) read through ``PageReading`` as a PNG and as a PDF, each column in order.

Runs only inside an OCR engine's env (Pillow, pypdfium2, numpy; CI's ``OCR worker`` legs
install the ``rapidocr`` lock): PP-OCRv6 where the hidden, test-only ``OMNIA_INFER_OCR_MODEL_DIR``
names a folder holding the model's pinned files (``omnia-infer models fetch pp-ocrv6-small``
writes them under ``<models>/ocr/pp-ocrv6-small``), Apple's Vision where it runs (macOS).
Skipped everywhere else."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import pytest

from omnia_infer.engines.ocr.backends.rapidocr.worker.apple.reader import AppleVisionReader
from omnia_infer.engines.ocr.backends.rapidocr.worker.ppocr.reader import RapidOcrReader
from omnia_infer.engines.ocr.worker.reading import OcrRequest, PageReading

MODEL_DIR = os.environ.get("OMNIA_INFER_OCR_MODEL_DIR", "")
#: The most character errors a reader may make on the clean and scanned pages.
MAX_CER = 0.02


def _model_dir() -> Path:
    """The pinned PP-OCRv6 files, checked by their sha256; skips the test without them."""
    from omnia_infer.library.catalog.entries.weights import WEIGHTS

    if not MODEL_DIR:
        pytest.skip("OMNIA_INFER_OCR_MODEL_DIR names no model folder")
    folder = Path(MODEL_DIR)
    for asset in WEIGHTS["pp-ocrv6-small/onnx"]:
        path = folder / asset.path
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != asset.sha256:
            pytest.fail(f"{path} is not the pinned {asset.path}")
    return folder


def _reader(name: str):
    pytest.importorskip("PIL")
    pytest.importorskip("pypdfium2")
    pytest.importorskip("numpy")
    if name == "rapidocr":
        pytest.importorskip("rapidocr")
        return RapidOcrReader("pp-ocrv6-small", _model_dir())
    if not AppleVisionReader.available():
        pytest.skip("Apple's Vision runs on macOS only")
    return AppleVisionReader("pp-ocrv6-small", Path("."))


@pytest.fixture(scope="module")
def pages():
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    from scripts.bench.ocr_engines import PageMaker

    return {page.name: page for page in PageMaker().pages()}


def _png(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _pdf(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PDF", resolution=200)
    return buffer.getvalue()


@pytest.mark.parametrize("reader", ["rapidocr", "apple_vision"])
@pytest.mark.parametrize("page", ["1col-clean", "2col-scan"])
def test_a_page_reads_in_order_as_a_png_and_as_a_pdf(pages, reader, page):
    from scripts.bench.ocr_engines import TextScore

    loaded = _reader(reader)
    loaded.load()
    made = pages[page]
    for data, dpi in ((_png(made.image), 200), (_pdf(made.image), 200)):
        reply = PageReading(loaded).read(OcrRequest(data, "en", 0, dpi))
        assert reply["reader"] == reader and reply["pages"] == 1
        assert TextScore.cer(reply["text"], made.truth) < MAX_CER, reply["text"]
        words = [w for block in reply["blocks"] for line in block["lines"]
                 for w in line["words"]]
        assert words and all(0.0 <= w["confidence"] <= 1.0 and len(w["bbox"]) == 4
                             for w in words)
    if page.startswith("2col"):  # the left column's last paragraph before the right's first
        assert reply["text"].index("impatiently") < reply["text"].index("You want to tell")
